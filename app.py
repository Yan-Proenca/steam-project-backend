import os
import json
import re
import functools
import uuid
import requests
from datetime import datetime, timezone

from flask import Flask, request, jsonify, g
from flask_cors import CORS
from supabase import create_client, Client
from dotenv import load_dotenv
import time
from google import genai
from google.genai import types, errors as genai_errors


load_dotenv()

app = Flask(__name__)
CORS(app)

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")
PROFESSOR_MASTER_KEY = os.getenv("PROFESSOR_MASTER_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not SUPABASE_URL or not SUPABASE_ANON_KEY:
    print(
        "⚠️  ALERTA: SUPABASE_URL / SUPABASE_ANON_KEY não configuradas. "
        "Elas são obrigatórias para TODAS as rotas de usuário final, pois é "
        "isso que faz o RLS ser aplicado por usuário. Pegue a 'anon/public "
        "key' em Supabase → Settings → API."
    )
if not SUPABASE_SERVICE_KEY:
    print(
        "⚠️  AVISO: SUPABASE_SERVICE_KEY não configurada — /api/auth/cadastro "
        "e a revogação de sessão em /api/auth/logout não vão funcionar."
    )
supabase_admin: Client = (
    create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY) if SUPABASE_SERVICE_KEY else None
)

genai_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


# =============================================================================
# HELPERS GERAIS
# =============================================================================
def _parse_dt(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def _uuid_valido(valor):
    """
    True se `valor` for None/vazio (campo opcional) OU um UUID bem formado.
    Usada para validar FKs opcionais (ex: sticker_recompensa_id) ANTES do
    insert/update, trocando um 500 cru do Postgres (22P02) por um 400
    amigável — geralmente sinal de que o front mandou o campo errado
    (ex: o `nome`/slug do sticker em vez do `id`).
    """
    if not valor:
        return True
    try:
        uuid.UUID(str(valor))
        return True
    except (ValueError, AttributeError, TypeError):
        return False


def _parse_data_br(valor):
    """
    Normaliza uma data recebida do body para o formato ISO (AAAA-MM-DD)
    que o Postgres espera, aceitando dois formatos de entrada:
      - "DD/MM/AAAA"      (formato brasileiro — o que o front deve enviar)
      - "AAAA-MM-DD..."   (ISO, já pronto — aceito como fallback)
    Retorna None se `valor` for vazio/None (campo opcional).
    Levanta ValueError com mensagem amigável se o formato for irreconhecível
    ou a data não existir (ex: 31/02/2026).
    """
    if not valor:
        return None
    valor = str(valor).strip()

    if re.match(r"^\d{4}-\d{2}-\d{2}", valor):
        return valor

    m = re.match(r"^(\d{2})/(\d{2})/(\d{4})$", valor)
    if not m:
        raise ValueError("Data inválida. Use o formato DD/MM/AAAA.")

    dia, mes, ano = m.groups()
    try:
        datetime(int(ano), int(mes), int(dia))  # valida que a data existe de fato
    except ValueError:
        raise ValueError("Data inválida. Confira o dia e o mês informados.")
    return f"{ano}-{mes}-{dia}"


def _success(data=None, status=200):
    return jsonify({"success": True, "data": data}), status


def _error(message, status=400):
    return jsonify({"success": False, "error": message}), status


def _get_token_from_header():
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        return auth_header.split(" ", 1)[1].strip()
    return None


# =============================================================================
# VALIDAÇÃO DE E-MAIL E SENHA (cadastro/login)
# =============================================================================
_EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")

_SENHA_MAIUSCULA = re.compile(r"[A-Z]")
_SENHA_MINUSCULA = re.compile(r"[a-z]")
_SENHA_NUMERO = re.compile(r"[0-9]")
_SENHA_ESPECIAL = re.compile(r"[^A-Za-z0-9]")


def _normalizar_email(valor: str) -> str:
    """strip() + lower() — normalização padrão aplicada antes de validar/gravar."""
    return (valor or "").strip().lower()


def _validar_email(email: str):
    """
    Valida formato de e-mail via regex, já assumindo que `email` foi
    normalizado por `_normalizar_email` (strip + lower) antes.
    Retorna (True, None) se válido, ou (False, "mensagem de erro").
    """
    if not email:
        return False, "O e-mail é obrigatório."
    if not _EMAIL_REGEX.match(email):
        return False, "E-mail inválido. Verifique o formato digitado."
    return True, None


def _validar_senha(senha: str):
    """
    Exige mínimo de 8 caracteres, com pelo menos 1 letra maiúscula,
    1 letra minúscula, 1 número e 1 caractere especial.
    Retorna (True, None) se válida, ou (False, "mensagem de erro").
    """
    if not senha:
        return False, "A senha é obrigatória."
    if len(senha) < 8:
        return False, "A senha deve ter no mínimo 8 caracteres."
    if not _SENHA_MAIUSCULA.search(senha):
        return False, "A senha deve conter pelo menos 1 letra maiúscula."
    if not _SENHA_MINUSCULA.search(senha):
        return False, "A senha deve conter pelo menos 1 letra minúscula."
    if not _SENHA_NUMERO.search(senha):
        return False, "A senha deve conter pelo menos 1 número."
    if not _SENHA_ESPECIAL.search(senha):
        return False, "A senha deve conter pelo menos 1 caractere especial (ex: !@#$%&*)."
    return True, None


def _is_rate_limit_error(exc: Exception) -> bool:
    """
    Detecta se uma exceção do SDK do Supabase Auth corresponde a rate limit
    de envio de e-mail (HTTP 429). O serviço de e-mail embutido do Supabase
    tem um limite muito baixo por padrão (2-4 e-mails/hora) — ver nota
    "CONFIGURAÇÃO DE SMTP" no topo do supabase_schema_completo.sql.
    """
    texto = str(exc).lower()
    status = getattr(exc, "status", None) or getattr(exc, "code", None)
    return status == 429 or "429" in texto or "rate limit" in texto or "too many requests" in texto


# =============================================================================
# UPLOAD DE ARQUIVOS — BUCKET ÚNICO "anexos_geral"
# =============================================================================
_ANEXOS_EXTENSOES_PERMITIDAS = {
    "pdf", "docx", "pptx", "xlsx", "zip",
    "png", "jpg", "jpeg", "txt", "py", "ipynb",
}
_ANEXOS_TAMANHO_MAXIMO_BYTES = 20 * 1024 * 1024  # 20 MB


def _upload_anexo_geral(db: Client, arquivo, prefixo: str):
    """
    Sobe `arquivo` (werkzeug FileStorage) para o bucket compartilhado
    "anexos_geral", sob o prefixo informado (ex: "missoes/", "entregas/"),
    com nome gerado via uuid.uuid4() para evitar colisões/sobrescritas.

    Retorna (url_publica, None) em caso de sucesso, ou (None, "mensagem de
    erro") em caso de falha de validação (extensão/tamanho) — nunca lança
    exceção por validação, só por falha de rede/Storage.
    """
    if not arquivo or not arquivo.filename:
        return None, "Nenhum arquivo selecionado."

    extensao = arquivo.filename.rsplit(".", 1)[-1].lower() if "." in arquivo.filename else ""
    if extensao not in _ANEXOS_EXTENSOES_PERMITIDAS:
        permitidas = ", ".join(sorted(_ANEXOS_EXTENSOES_PERMITIDAS))
        return None, f"Tipo de arquivo não permitido. Use um dos formatos: {permitidas}."

    conteudo = arquivo.read()
    if len(conteudo) > _ANEXOS_TAMANHO_MAXIMO_BYTES:
        return None, "Arquivo muito grande. O limite é 20 MB."

    # 🔒 Nome sempre gerado via uuid4() — nunca usa o nome original do
    # arquivo enviado pelo usuário, evitando colisões e path traversal.
    nome_arquivo = f"{prefixo}{uuid.uuid4()}.{extensao}"
    db.storage.from_("anexos_geral").upload(
        path=nome_arquivo,
        file=conteudo,
        file_options={"content-type": arquivo.content_type or "application/octet-stream"},
    )
    url = db.storage.from_("anexos_geral").get_public_url(nome_arquivo)
    return url, None


# =============================================================================
# CLIENTES SUPABASE POR REQUISIÇÃO (ANON KEY + JWT DO USUÁRIO)
# =============================================================================
def _new_anon_client() -> Client:
    """
    Cria uma instância NOVA do client Supabase com a ANON KEY, sem sessão.
    Usada para operações de auth públicas (sign_up / sign_in_with_password)
    e como base do client autenticado por requisição.

    IMPORTANTE: sempre uma instância nova, nunca um singleton global. O SDK
    do Supabase guarda a sessão de auth internamente no client e dispara
    `on_auth_state_change` a cada login, o que MUTA os headers desse client.
    Reutilizar um client global entre requisições concorrentes (gunicorn
    com múltiplas threads/workers) vazaria a sessão de um usuário para a
    requisição de outro usuário.
    """
    return create_client(SUPABASE_URL, SUPABASE_ANON_KEY)


def get_user_supabase() -> Client:
    """
    Retorna um client Supabase (ANON KEY) autenticado com o Bearer JWT do
    usuário da requisição HTTP atual — para tabelas (PostgREST) e Storage.

    Sobrescrevemos `client.options.headers["Authorization"]` (mantendo
    "apikey" = anon key) ANTES de tocar em `.postgrest` ou `.storage`, pois
    ambos são inicializados de forma preguiçosa a partir desse mesmo dict de
    headers. Isso garante que TANTO as queries em tabelas QUANTO os uploads
    de arquivo respeitem o RLS do usuário logado — não só o Postgrest.
    `.postgrest.auth(token)` é chamado também, explicitamente, por clareza
    e redundância.

    Cacheado em `flask.g` (escopo de uma única requisição HTTP).
    """
    cached = getattr(g, "supabase_user_client", None)
    if cached is not None:
        return cached

    token = _get_token_from_header()
    if not token:
        raise PermissionError("Token de autenticação não fornecido.")

    client = _new_anon_client()
    client.options.headers["Authorization"] = f"Bearer {token}"
    client.postgrest.auth(token)

    g.supabase_user_client = client
    return client


# =============================================================================
# MIDDLEWARES DE AUTENTICAÇÃO / AUTORIZAÇÃO
# =============================================================================
def token_required(f):
    """
    Valida o JWT, monta o client Supabase escopado ao usuário (RLS) e
    injeta `current_user` (id, nome, role, email) na rota decorada.
    """
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        token = _get_token_from_header()
        if not token:
            return _error("Token de autenticação não fornecido.", 401)
        try:
            db = get_user_supabase()

            user_resp = db.auth.get_user(token)
            auth_user = user_resp.user if user_resp else None
            if not auth_user:
                return _error("Token inválido ou expirado.", 401)

            perfil_r = (
                db.table("perfis")
                .select("id, nome, role, email")
                .eq("id", auth_user.id)
                .execute()
            )
            if not perfil_r.data:
                return _error("Perfil não encontrado.", 401)

            kwargs["current_user"] = perfil_r.data[0]
        except PermissionError as e:
            return _error(str(e), 401)
        except Exception as e:
            return _error(f"Falha na autenticação: {str(e)}", 401)
        return f(*args, **kwargs)
    return wrapper


def professor_required(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        current_user = kwargs.get("current_user")
        if not current_user or current_user.get("role") != "professor":
            return _error("Acesso restrito a professores.", 403)
        return f(*args, **kwargs)
    return wrapper


# =============================================================================
# VALIDAÇÃO DE POSSE (CAMADA 2 — checagem explícita além do RLS)
# -----------------------------------------------------------------------------
def _sala_do_professor(db, sala_id, professor_id):
    r = (
        db.table("salas")
        .select("*")
        .eq("id", sala_id)
        .eq("professor_id", professor_id)
        .execute()
    )
    return r.data[0] if r.data else None


def _periodo_da_sala(db, periodo_id, sala_id, professor_id):
    if not _sala_do_professor(db, sala_id, professor_id):
        return None
    r = (
        db.table("periodos")
        .select("*")
        .eq("id", periodo_id)
        .eq("sala_id", sala_id)
        .execute()
    )
    return r.data[0] if r.data else None


def _missao_da_sala(db, missao_id, sala_id, professor_id):
    if not _sala_do_professor(db, sala_id, professor_id):
        return None
    r = (
        db.table("missoes")
        .select("*")
        .eq("id", missao_id)
        .eq("sala_id", sala_id)
        .execute()
    )
    return r.data[0] if r.data else None


def _equipe_da_sala(db, equipe_id, sala_id, professor_id):
    if not _sala_do_professor(db, sala_id, professor_id):
        return None
    r = (
        db.table("equipes")
        .select("*")
        .eq("id", equipe_id)
        .eq("sala_id", sala_id)
        .execute()
    )
    return r.data[0] if r.data else None


def _membro_da_equipe(db, equipe_id, aluno_id) -> bool:
    """
    Camada 2: confirma que `aluno_id` é de fato membro de `equipe_id`, além
    do RLS (policy equipe_tarefas_*/equipe_avisos_* já bloqueiam quem não é
    membro, mas repetimos a checagem aqui para devolver um 403 com mensagem
    clara em vez de um 404/sucesso vazio genérico do PostgREST).
    """
    r = (
        db.table("equipe_membros")
        .select("aluno_id")
        .eq("equipe_id", equipe_id)
        .eq("aluno_id", aluno_id)
        .execute()
    )
    return bool(r.data)


def _material_da_sala(db, material_id, sala_id, professor_id):
    if not _sala_do_professor(db, sala_id, professor_id):
        return None
    r = (
        db.table("biblioteca_materiais")
        .select("*")
        .eq("id", material_id)
        .eq("sala_id", sala_id)
        .execute()
    )
    return r.data[0] if r.data else None


def _progresso_da_sala_professor(db, progresso_id, professor_id):
    """
    Retorna o registro de progresso_missoes (com perfil do aluno e dados da
    missão embutidos) apenas se a missão associada pertencer a uma sala do
    professor autenticado. Usado por ver_entrega/corrigir_entrega para
    impedir que um professor veja ou corrija entregas de salas alheias.
    """
    prog_r = (
        db.table("progresso_missoes")
        .select(
            "*, perfis(id, nome, email), "
            "missoes(id, titulo, sala_id, peso_nota, periodo_id, sticker_recompensa_id)"
        )
        .eq("id", progresso_id)
        .execute()
    )
    if not prog_r.data:
        return None
    progresso = prog_r.data[0]
    missao = progresso.get("missoes")
    if not missao or not missao.get("sala_id"):
        return None
    if not _sala_do_professor(db, missao["sala_id"], professor_id):
        return None
    return progresso


# =============================================================================
# LÓGICA DE NEGÓCIO — TRILHA / GAMIFICAÇÃO (aluno)
# =============================================================================
def _get_vinculo_aluno(db, aluno_id: str):
    """Retorna o sala_id em que o aluno está matriculado, ou None."""
    r = db.table("aluno_salas").select("sala_id").eq("aluno_id", aluno_id).execute()
    return r.data[0]["sala_id"] if r.data else None


def _periodo_acessivel(db, aluno_id: str, sala_id: str, periodo_id: str) -> bool:
    """
    Um período só é acessível se todos os períodos anteriores (por ordem de
    criação) já tiverem 100% das missões PUBLICADAS validadas pelo professor.

    Implementação via RPC para a função SQL `_periodo_acessivel_sql`
    (supabase_schema_completo.sql, Seção 4) — mesma fonte de verdade usada
    por `missao_desbloqueada()`, para nunca mais divergir entre trilha,
    consulta e envio.
    """
    if not periodo_id:
        return True
    r = db.rpc("_periodo_acessivel_sql", {
        "p_aluno_id": aluno_id,
        "p_sala_id": sala_id,
        "p_periodo_id": periodo_id,
    }).execute()
    return bool(r.data)


def _missao_desbloqueada(db, aluno_id: str, missao_id: str) -> bool:
    """
    REGRA ÚNICA de desbloqueio na trilha — usada por TODAS as rotas que
    precisam decidir se uma missão está acessível para um aluno (trilha,
    consulta de uma missão, envio de entrega). Delega para a função SQL
    `missao_desbloqueada` (SECURITY DEFINER), que é a fonte de verdade
    única: publicada + todas as publicadas anteriores do mesmo período
    já corrigidas (validada_professor=TRUE) para este aluno.

    Antes desta unificação, cada uma dessas três rotas tinha sua própria
    lógica de desbloqueio, e elas divergiam entre si — esse era o bug
    relatado. Agora todas chamam este único helper.
    """
    r = db.rpc("missao_desbloqueada", {
        "p_aluno_id": aluno_id,
        "p_missao_id": missao_id,
    }).execute()
    return bool(r.data)


def _serializar_missao_para_aluno(missao: dict, desbloqueada: bool) -> dict:
    """
    Aplica a regra de rascunho/publicação na camada de aplicação (o RLS do
    banco permite ao aluno ler a LINHA inteira mesmo em rascunho — ver nota
    em supabase_schema_completo.sql, policy "missoes_select" — porque a
    decisão de produto foi: rascunho aparece bloqueado/cinza na trilha, só o
    CONTEÚDO fica oculto).

    Quando a missão está em rascunho, devolve apenas os campos estruturais
    (id, ordem, status) e omite todo o conteúdo (titulo real é substituído
    por um placeholder, descricao/o_que_entregar/anexo_url/xp_reward/
    sticker ficam None) — o suficiente para o front desenhar um card
    bloqueado/cinza na posição certa da trilha, sem revelar o que é a
    atividade.
    """
    if missao.get("status") == "rascunho":
        return {
            "id": missao["id"],
            "ordem": missao.get("ordem"),
            "periodo_id": missao.get("periodo_id"),
            "status": "rascunho",
            "titulo": "Em breve",
            "descricao": None,
            "o_que_entregar": None,
            "anexo_url": None,
            "xp_reward": None,
            "peso_nota": None,
            "sticker_recompensa_id": None,
            "stickers": None,
            "data_limite": None,
            "modalidade": missao.get("modalidade"),
            "status_aluno": "bloqueada",
            "desbloqueada": False,
            "progresso": None,
        }
    saida = dict(missao)
    saida["desbloqueada"] = desbloqueada
    return saida


def _build_periodos_trilha(db, aluno_id: str, sala_id: str):
    """
    Monta a trilha de missões agrupada por período, com status por missão.

    Usa `_missao_desbloqueada` (RPC → função SQL única) para decidir, missão
    a missão, se ela está acessível — a MESMA regra usada por
    `ver_missao_aluno` (consulta) e `enviar_missao` (envio), eliminando a
    divergência que existia antes entre essas três rotas.

    Missões em rascunho aparecem na trilha (ocupando sua posição/ordem,
    bloqueadas/cinza) mas sem conteúdo — ver `_serializar_missao_para_aluno`.
    Rascunhos NUNCA contam para o total/concluídas (não são atividades
    "de verdade" ainda) nem bloqueiam quem está avançando (a regra de
    desbloqueio, no banco, já ignora rascunhos na contagem de pendências).
    """
    periodos = (
        db.table("periodos")
        .select("id, nome")
        .eq("sala_id", sala_id)
        .order("criado_em")
        .execute().data
    )
    if not periodos:
        return [], 0, 0

    periodo_ids = [p["id"] for p in periodos]
    todas_missoes = (
        db.table("missoes")
        .select("*, stickers(imagem_url, nome, raridade)")
        .eq("sala_id", sala_id)
        .in_("periodo_id", periodo_ids)
        .order("ordem")
        .execute().data
    )

    ids_todas = [m["id"] for m in todas_missoes]
    progressos = (
        db.table("progresso_missoes")
        .select("*")
        .eq("aluno_id", aluno_id)
        .in_("missao_id", ids_todas)
        .execute().data
        if ids_todas else []
    )
    prog_idx = {p["missao_id"]: p for p in progressos}

    missoes_publicadas = [m for m in todas_missoes if m.get("status") == "publicada"]
    total = len(missoes_publicadas)
    concluidas = sum(
        1 for p in progressos
        if p.get("validada_professor") and p["missao_id"] in {m["id"] for m in missoes_publicadas}
    )

    periodos_trilha = []
    for periodo in periodos:
        missoes_periodo = [m for m in todas_missoes if m.get("periodo_id") == periodo["id"]]
        acessivel = _periodo_acessivel(db, aluno_id, sala_id, periodo["id"])

        missoes_out = []
        for m in missoes_periodo:
            prog = prog_idx.get(m["id"])
            desbloqueada = _missao_desbloqueada(db, aluno_id, m["id"])

            missao_serializada = _serializar_missao_para_aluno(m, desbloqueada)
            if m.get("status") == "publicada":
                if prog and prog.get("validada_professor"):
                    status_aluno = "concluida"
                elif not desbloqueada:
                    status_aluno = "bloqueada"
                elif prog and prog.get("status") == "corrigido":
                    status_aluno = "corrigida_sem_validacao"
                elif prog and prog.get("status") == "entregue":
                    status_aluno = "entregue"
                else:
                    status_aluno = "disponivel"
                missao_serializada["status_aluno"] = status_aluno
                missao_serializada["progresso"] = prog

            missoes_out.append(missao_serializada)

        periodos_trilha.append({**periodo, "missoes": missoes_out, "acessivel": acessivel})

    return periodos_trilha, total, concluidas


def _build_equipe_map_periodo(db, sala_id: str, periodo_id):
    """Retorna {aluno_id: nome_da_equipe} para o período informado (ou toda a sala)."""
    q = db.table("equipes").select("id, nome").eq("sala_id", sala_id)
    if periodo_id:
        q = q.eq("periodo_id", periodo_id)
    equipes = q.execute().data
    if not equipes:
        return {}

    equipe_ids = [e["id"] for e in equipes]
    nomes = {e["id"]: e["nome"] for e in equipes}
    membros = (
        db.table("equipe_membros")
        .select("equipe_id, aluno_id")
        .in_("equipe_id", equipe_ids)
        .execute().data
    )
    return {m["aluno_id"]: nomes.get(m["equipe_id"], "—") for m in membros}


def _equipe_do_aluno_no_periodo(db, aluno_id: str, sala_id: str, periodo_id):
    """
    Retorna a equipe (id, nome, membros) do aluno no período informado, ou
    None se ele não tem equipe nesse período. Usada para missões de
    modalidade='equipe': a decisão de produto é que o aluno PRECISA estar
    em uma equipe do período da missão para visualizar o conteúdo completo
    e enviar — sem equipe, ver_missao_aluno/enviar_missao bloqueiam com uma
    mensagem explicando o motivo (em vez de um 403 genérico).
    """
    q = db.table("equipes").select("id, nome").eq("sala_id", sala_id)
    q = q.eq("periodo_id", periodo_id) if periodo_id else q.is_("periodo_id", None)
    equipes = q.execute().data
    if not equipes:
        return None

    equipe_ids = [e["id"] for e in equipes]
    membro_r = (
        db.table("equipe_membros")
        .select("equipe_id")
        .eq("aluno_id", aluno_id)
        .in_("equipe_id", equipe_ids)
        .execute().data
    )
    if not membro_r:
        return None

    equipe_id = membro_r[0]["equipe_id"]
    equipe = next((e for e in equipes if e["id"] == equipe_id), None)
    if not equipe:
        return None

    membros_r = (
        db.table("equipe_membros")
        .select("perfis(id, nome)")
        .eq("equipe_id", equipe_id)
        .execute().data
    )
    membros = [m["perfis"] for m in membros_r if m.get("perfis")]
    return {"id": equipe["id"], "nome": equipe["nome"], "membros": membros}


# =============================================================================
# ROTA DE SAÚDE
# =============================================================================
@app.route("/")
def health():
    return _success({"status": "online", "service": "Plataforma Educacional Gamificada API"})


# =============================================================================
# AUTENTICAÇÃO
# =============================================================================
@app.route("/api/auth/cadastro", methods=["POST"])
def cadastro():
    """
    Cadastra um novo usuário (professor ou aluno) e já o confirma
    automaticamente, permitindo login imediato sem validação por e-mail.
    """
    if supabase_admin is None:
        return _error("Serviço de cadastro indisponível (SUPABASE_SERVICE_KEY não configurada).", 500)

    body = request.get_json() or {}
    email = _normalizar_email(body.get("email", ""))
    password = body.get("senha", "")
    nome = body.get("nome", "").strip()
    role = body.get("role", "aluno")
    chave_mestra = body.get("chave_mestra", "")

    if not nome:
        return _error("Nome, e-mail e senha são obrigatórios.")

    email_ok, email_erro = _validar_email(email)
    if not email_ok:
        return _error(email_erro)

    senha_ok, senha_erro = _validar_senha(password)
    if not senha_ok:
        return _error(senha_erro)

    if role == "professor" and chave_mestra != PROFESSOR_MASTER_KEY:
        return _error("Chave mestra de professor incorreta.", 403)

    try:
        auth_client = _new_anon_client()
        auth_response = auth_client.auth.sign_up({
            "email": email,
            "password": password,
            "options": {"data": {"nome": nome, "role": role}},
        })
        if not auth_response.user:
            return _error("Falha ao criar usuário no Supabase Auth.", 500)

        user = auth_response.user

        try:
            supabase_admin.auth.admin.update_user_by_id(
                user.id,
                {"email_confirm": True}
            )
        except Exception:
            pass

        supabase_admin.table("perfis").upsert({
            "id": user.id,
            "nome": nome,
            "role": role,
            "email": email,
        }, on_conflict="id").execute()

        return _success({
            "message": "Cadastro realizado com sucesso! Já pode fazer login."
        }, 201)

    except Exception as e:
        if _is_rate_limit_error(e):
            return _error(
                "Muitas tentativas de cadastro em pouco tempo. Aguarde alguns minutos e tente novamente.",
                429,
            )
        return _error(f"Erro ao cadastrar: {str(e)}", 400)

@app.route("/api/auth/esqueci-senha", methods=["POST"])
def esqueci_senha():
    """
    Gera o link de recuperação de forma administrativa no Supabase[cite: 1] 
    e envia o e-mail diretamente pelo back-end através da API REST do EmailJS[cite: 2].
    """
    body = request.get_json() or {}
    email = _normalizar_email(body.get("email", ""))

    email_ok, email_erro = _validar_email(email)
    if not email_ok:
        return _error(email_erro)

    if supabase_admin is None:
        return _error("Serviço indisponível.", 500)

    try:
        response = supabase_admin.auth.admin.generate_link({
            "type": "recovery",
            "email": email
        })
        
        properties =  getattr(response, "properties", None)

        if isinstance(properties, dict):
            action_link = properties.get("action_link")
        else:
            action_link = getattr(properties, "action_link", None)

        if not action_link:
            raise RuntimeError(
                "Supabase não retorno o link de recuperação"
            )
        
        if action_link:
            url_emailjs = "https://api.emailjs.com/api/v1.0/email/send"
            
            payload = {
                "service_id": os.getenv("EMAILJS_SERVICE_ID"),
                "template_id": os.getenv("EMAILJS_TEMPLATE_ID"),
                "user_id": os.getenv("EMAILJS_PUBLIC_KEY"),
                "accessToken": os.getenv("EMAILJS_PRIVATE_KEY"),
                "template_params": {
                    "to_email": email,
                    "reset_link": action_link,
                }
            }

            print(f"📦 Payload enviado para o EmailJS: {json.dumps(payload, indent=2)}")
            resp = requests.post(url_emailjs, json=payload)
            print(f"📡 Status Code EmailJS: {resp.status_code}")
            print(f"📄 Resposta EmailJS: {resp.text}")
            
            if resp.status_code != 200:
                print(f"⚠️ Erro ao enviar e-mail via EmailJS: {resp.text}")
            resp = requests.post(url_emailjs, json=payload)
            
            if resp.status_code != 200:
                print(f"⚠️ Erro ao enviar e-mail via EmailJS: {resp.text}")

    except Exception as e:
        print(f"⚠️ Erro ao processar recuperação: {str(e)}")

    return _success({
        "message": "Se este e-mail estiver cadastrado, as instruções de recuperação foram enviadas."
    })


@app.route("/api/auth/redefinir-senha", methods=["POST"])
@token_required
def redefinir_senha(current_user):
    """
    Redefine a senha do usuário autenticado. O "token" aqui é o access_token
    de recuperação que o Supabase emite ao clicar no link enviado pelo EmailJS.
    """
    body = request.get_json() or {}
    nova_senha = body.get("senha", "")

    senha_ok, senha_erro = _validar_senha(nova_senha)
    if not senha_ok:
        return _error(senha_erro)

    token = _get_token_from_header()
    try:
        auth_client = _new_anon_client()
        auth_client.auth._request("PUT", "user", body={"password": nova_senha}, jwt=token)
        return _success({"message": "Senha redefinida com sucesso."})
    except Exception as e:
        return _error(f"Não foi possível redefinir a senha: {str(e)}", 400)


@app.route("/api/auth/login", methods=["POST"])
def login():
    """
    Autentica o usuário e retorna access_token + refresh_token + perfil.

    SEGURANÇA: `sign_in_with_password` roda num client ANON KEY novo e
    descartável (nunca um client global — evita vazar sessão entre
    requisições concorrentes). Assim que temos o `access_token` da sessão
    recém-criada, buscamos o perfil com um client autenticado NESSE token
    (não com a service key) — `perfis_select` permite a qualquer usuário
    autenticado ler perfis, então isso não expõe nada além do padrão já
    definido pelo RLS.
    """
    body = request.get_json() or {}
    email = _normalizar_email(body.get("email", ""))
    password = body.get("senha", "")

    email_ok, email_erro = _validar_email(email)
    if not email_ok:
        return _error(email_erro)
    if not password:
        return _error("A senha é obrigatória.")

    try:
        auth_client = _new_anon_client()
        response = auth_client.auth.sign_in_with_password({"email": email, "password": password})
        if not response.user or not response.session:
            return _error("Credenciais inválidas.", 401)

        access_token = response.session.access_token

        user_client = _new_anon_client()
        user_client.options.headers["Authorization"] = f"Bearer {access_token}"
        user_client.postgrest.auth(access_token)

        perfil_r = (
            user_client.table("perfis")
            .select("id, nome, role, email, xp")
            .eq("id", response.user.id)
            .execute()
        )
        perfil = perfil_r.data[0] if perfil_r.data else None

        return _success({
            "access_token": access_token,
            "refresh_token": response.session.refresh_token,
            "user": perfil,
        })
    except Exception as e:
        return _error(f"Erro ao fazer login: {str(e)}", 401)


@app.route("/api/auth/logout", methods=["POST"])
@token_required
def logout(current_user):
    """
    Revoga a sessão (refresh token) associada ao JWT atual.

    SEGURANÇA: `client.auth.sign_out()` do SDK depende de uma sessão
    guardada localmente pelo próprio SDK (via sign_in/set_session), que
    este backend stateless nunca mantém entre requisições. Por isso usamos
    a Admin API (`auth.admin.sign_out(jwt)`) para revogar explicitamente
    ESSE token específico. É uma operação administrativa sobre sessões de
    auth — não é leitura/escrita de dado de negócio — então não reintroduz
    o problema de bypass de RLS que este refactor resolve.
    """
    token = _get_token_from_header()
    try:
        if supabase_admin and token:
            supabase_admin.auth.admin.sign_out(token, scope="global")
    except Exception:
        pass
    return _success({"message": "Sessão encerrada."})


# =============================================================================
# PROFESSOR — SALAS
# =============================================================================
@app.route("/api/professor/salas", methods=["GET"])
@token_required
@professor_required
def listar_salas(current_user):
    db = get_user_supabase()
    professor_id = current_user["id"]
    salas = db.table("salas").select("*").eq("professor_id", professor_id).execute().data
    for sala in salas:
        sid = sala["id"]
        missoes_r = db.table("missoes").select("*", count="exact").eq("sala_id", sid).execute()
        alunos_r = db.table("aluno_salas").select("*", count="exact").eq("sala_id", sid).execute()
        sala["total_missoes"] = missoes_r.count or 0
        sala["total_alunos"] = alunos_r.count or 0
    return _success(salas)


@app.route("/api/professor/salas", methods=["POST"])
@token_required
@professor_required
def criar_sala(current_user):
    db = get_user_supabase()
    body = request.get_json() or {}
    nome_sala = body.get("nome", "").strip()
    if not nome_sala:
        return _error("O nome da sala é obrigatório.")
    try:
        codigo_sala = str(uuid.uuid4()).replace("-", "")[:6].upper()
        r = db.table("salas").insert({
            "nome": nome_sala,
            "professor_id": current_user["id"],
            "codigo_acesso": codigo_sala,
        }).execute()
        return _success(r.data[0], 201)
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/professor/salas/<sala_id>", methods=["GET"])
@token_required
@professor_required
def detalhes_sala(current_user, sala_id):
    db = get_user_supabase()
    sala = _sala_do_professor(db, sala_id, current_user["id"])
    if not sala:
        return _error("Sala não encontrada ou sem permissão.", 404)

    periodo_filtro = request.args.get("periodo_id")

    missoes = db.table("missoes").select("*").eq("sala_id", sala_id).order("ordem").execute().data
    periodos = db.table("periodos").select("id, nome").eq("sala_id", sala_id).execute().data

    equipes_q = db.table("equipes").select("*, periodos(nome)").eq("sala_id", sala_id)
    if periodo_filtro:
        equipes_q = equipes_q.eq("periodo_id", periodo_filtro)
    equipes = equipes_q.execute().data

    alunos_r = (
        db.table("aluno_salas")
        .select("perfis(id, nome, email)")
        .eq("sala_id", sala_id)
        .execute().data
    )
    alunos = [item["perfis"] for item in alunos_r if item.get("perfis")]

    return _success({
        "sala": sala,
        "missoes": missoes,
        "equipes": equipes,
        "alunos": alunos,
        "periodos": periodos,
    })


@app.route("/api/professor/salas/<sala_id>", methods=["DELETE"])
@token_required
@professor_required
def excluir_sala(current_user, sala_id):
    db = get_user_supabase()
    if not _sala_do_professor(db, sala_id, current_user["id"]):
        return _error("Sala não encontrada ou sem permissão.", 404)
    try:
        missoes_r = db.table("missoes").select("id").eq("sala_id", sala_id).execute().data
        missao_ids = [m["id"] for m in missoes_r]

        equipes_r = db.table("equipes").select("id").eq("sala_id", sala_id).execute().data
        equipe_ids = [e["id"] for e in equipes_r]

        if equipe_ids:
            db.table("equipe_membros").delete().in_("equipe_id", equipe_ids).execute()
        db.table("equipes").delete().eq("sala_id", sala_id).execute()

        if missao_ids:
            db.table("progresso_missoes").delete().in_("missao_id", missao_ids).execute()
        db.table("missoes").delete().eq("sala_id", sala_id).execute()

        db.table("periodos").delete().eq("sala_id", sala_id).execute()
        db.table("aluno_salas").delete().eq("sala_id", sala_id).execute()
        db.table("salas").delete().eq("id", sala_id).execute()

        return _success({"message": "Sala excluída permanentemente."})
    except Exception as e:
        return _error(str(e), 500)



@app.route("/api/professor/salas/<sala_id>/toggle-jogos", methods=["PATCH"])
@token_required
@professor_required
def toggle_jogos_sala(current_user, sala_id):
    db = get_user_supabase()
    
    sala = _sala_do_professor(db, sala_id, current_user["id"])
    if not sala:
        return _error("Sala não encontrada ou sem permissão.", 404)

    body = request.get_json() or {}
    bloqueado = body.get("jogos_bloqueados")

    if not isinstance(bloqueado, bool):
        return _error("O valor de 'jogos_bloqueados' deve ser booleano (true ou false).", 400)

    try:
        r = (
            db.table("salas")
            .update({"jogos_bloqueados": bloqueado})
            .eq("id", sala_id)
            .execute()
        )
        status_texto = "bloqueados" if bloqueado else "liberados"
        return _success({
            "message": f"Painel de jogos {status_texto} com sucesso!",
            "jogos_bloqueados": bloqueado
        })
    except Exception as e:
        return _error(str(e), 500)


# =============================================================================
# PROFESSOR — PERÍODOS (QUADRIMESTRES)
# =============================================================================
@app.route("/api/professor/salas/<sala_id>/periodos", methods=["GET"])
@token_required
@professor_required
def listar_periodos(current_user, sala_id):
    db = get_user_supabase()
    if not _sala_do_professor(db, sala_id, current_user["id"]):
        return _error("Sala não encontrada ou sem permissão.", 404)

    periodos = (
        db.table("periodos")
        .select("id, nome, meta_missoes, criado_em")
        .eq("sala_id", sala_id)
        .order("criado_em")
        .execute().data
    )
    for p in periodos:
        cnt = (
            db.table("missoes")
            .select("*", count="exact")
            .eq("sala_id", sala_id)
            .eq("periodo_id", p["id"])
            .execute()
        )
        p["total_missoes"] = cnt.count or 0
    return _success(periodos)


@app.route("/api/professor/salas/<sala_id>/periodos", methods=["POST"])
@token_required
@professor_required
def criar_periodo(current_user, sala_id):
    db = get_user_supabase()
    if not _sala_do_professor(db, sala_id, current_user["id"]):
        return _error("Sala não encontrada ou sem permissão.", 404)

    body = request.get_json() or {}
    nome = body.get("nome", "").strip()
    if not nome:
        return _error("O nome do quadrimestre é obrigatório.")
    try:
        meta_missoes = max(1, min(15, int(body.get("meta_missoes", 5))))
    except (ValueError, TypeError):
        meta_missoes = 5

    try:
        r = db.table("periodos").insert({
            "sala_id": sala_id,
            "nome": nome,
            "meta_missoes": meta_missoes,
        }).execute()
        return _success(r.data[0], 201)
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/professor/salas/<sala_id>/periodos/<periodo_id>", methods=["DELETE"])
@token_required
@professor_required
def excluir_periodo(current_user, sala_id, periodo_id):
    db = get_user_supabase()
    if not _periodo_da_sala(db, periodo_id, sala_id, current_user["id"]):
        return _error("Período não encontrado ou sem permissão.", 404)
    try:
        db.table("periodos").delete().eq("id", periodo_id).execute()
        return _success({"message": "Período removido."})
    except Exception as e:
        return _error(str(e), 500)


# =============================================================================
# PROFESSOR — MISSÕES
# =============================================================================
def _ler_corpo_missao():
    """
    Lê os campos da missão tanto de JSON (Content-Type: application/json)
    quanto de multipart/form-data (quando um anexo é enviado junto).
    `request.files` só é populado em requisições multipart; nos demais
    casos, vem vazio — arquivo é sempre opcional.
    """
    if request.content_type and "multipart/form-data" in request.content_type:
        return request.form, request.files.get("anexo")
    return (request.get_json(silent=True) or {}), None


_STATUS_MISSAO_VALIDOS = {"rascunho", "publicada"}
_MODALIDADE_MISSAO_VALIDAS = {"individual", "equipe"}


def _ler_status_missao(body):
    """
    Lê e valida o campo "status" (rascunho/publicada) do corpo da
    requisição. Default: 'rascunho' — criar uma missão nunca a publica
    automaticamente (requisito: "salvar já disponibiliza a atividade" era o
    bug; agora é preciso publicar explicitamente).
    Retorna (status_valido, None) ou (None, "mensagem de erro").
    """
    status = (body.get("status") or "rascunho").strip().lower()
    if status not in _STATUS_MISSAO_VALIDOS:
        return None, f"Status inválido. Use um dos valores: {', '.join(sorted(_STATUS_MISSAO_VALIDOS))}."
    return status, None


def _ler_modalidade_missao(body):
    """
    Lê e valida o campo "modalidade" (individual/equipe). Default: 'individual'.
    Retorna (modalidade_valida, None) ou (None, "mensagem de erro").
    """
    modalidade = (body.get("modalidade") or "individual").strip().lower()
    if modalidade not in _MODALIDADE_MISSAO_VALIDAS:
        return None, f"Modalidade inválida. Use um dos valores: {', '.join(sorted(_MODALIDADE_MISSAO_VALIDAS))}."
    return modalidade, None


@app.route("/api/professor/salas/<sala_id>/missoes", methods=["POST"])
@token_required
@professor_required
def cadastrar_missao(current_user, sala_id):
    db = get_user_supabase()
    if not _sala_do_professor(db, sala_id, current_user["id"]):
        return _error("Sala não encontrada ou sem permissão.", 404)

    body, anexo = _ler_corpo_missao()
    titulo = body.get("titulo", "").strip()
    if not titulo:
        return _error("O título da missão não pode estar vazio.")
    try:
        ordem = int(body.get("ordem", 1))
    except (ValueError, TypeError):
        return _error("Número de ordem inválido.")

    periodo_id = body.get("periodo_id") or None
    if periodo_id and not _periodo_da_sala(db, periodo_id, sala_id, current_user["id"]):
        return _error("Quadrimestre inválido para esta sala.", 404)

    q_ordem = db.table("missoes").select("id").eq("sala_id", sala_id).eq("ordem", ordem)
    q_ordem = q_ordem.eq("periodo_id", periodo_id) if periodo_id else q_ordem.is_("periodo_id", None)
    if q_ordem.execute().data:
        return _error(f"Conflito de Ordem: já existe uma missão com o número de ordem {ordem} neste período.", 400)

    if periodo_id:
        cnt = db.table("missoes").select("id", count="exact").eq("periodo_id", periodo_id).execute()
        if (cnt.count or 0) >= 5:
            return _error("Limite atingido: este período já possui o máximo de 5 missões.", 400)

    sticker_recompensa_id = body.get("sticker_recompensa_id") or None
    if not _uuid_valido(sticker_recompensa_id):
        return _error("Sticker inválido. Selecione um sticker da lista.", 400)

    try:
        data_limite = _parse_data_br(body.get("data_limite"))
    except ValueError as e:
        return _error(str(e), 400)

    status, erro_status = _ler_status_missao(body)
    if erro_status:
        return _error(erro_status, 400)

    modalidade, erro_modalidade = _ler_modalidade_missao(body)
    if erro_modalidade:
        return _error(erro_modalidade, 400)

    anexo_url = None
    if anexo and anexo.filename:
        anexo_url, erro_anexo = _upload_anexo_geral(db, anexo, "missoes/")
        if erro_anexo:
            return _error(erro_anexo, 400)

    try:
        nova = {
            "sala_id": sala_id,
            "titulo": titulo,
            "descricao": body.get("descricao"),
            "o_que_entregar": body.get("o_que_entregar"),
            "ordem": ordem,
            "xp_reward": int(body.get("xp_reward", 0) or 0),
            "sticker_recompensa_id": sticker_recompensa_id,
            "data_limite": data_limite,
            "periodo_id": periodo_id,
            "peso_nota": float(body.get("peso_nota", 1) or 1),
            "anexo_url": anexo_url,
            "status": status,
            "modalidade": modalidade,
        }
        r = db.table("missoes").insert(nova).execute()
        return _success(r.data[0], 201)
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/professor/salas/<sala_id>/missoes/<missao_id>", methods=["PUT"])
@token_required
@professor_required
def editar_missao(current_user, sala_id, missao_id):
    db = get_user_supabase()
    missao_atual = _missao_da_sala(db, missao_id, sala_id, current_user["id"])
    if not missao_atual:
        return _error("Missão não encontrada ou sem permissão.", 404)

    body, anexo = _ler_corpo_missao()
    try:
        ordem = int(body.get("ordem", 1))
    except (ValueError, TypeError):
        return _error("Número de ordem inválido.")

    periodo_id = body.get("periodo_id") or None
    if periodo_id and not _periodo_da_sala(db, periodo_id, sala_id, current_user["id"]):
        return _error("Quadrimestre inválido para esta sala.", 404)

    q_ordem = (
        db.table("missoes")
        .select("id")
        .eq("sala_id", sala_id)
        .eq("ordem", ordem)
        .neq("id", missao_id)
    )
    q_ordem = q_ordem.eq("periodo_id", periodo_id) if periodo_id else q_ordem.is_("periodo_id", None)
    if q_ordem.execute().data:
        return _error(f"Conflito de Ordem: o número {ordem} já está em uso por outra missão.", 400)

    if periodo_id and missao_atual.get("periodo_id") != periodo_id:
        cnt = db.table("missoes").select("id", count="exact").eq("periodo_id", periodo_id).execute()
        if (cnt.count or 0) >= 5:
            return _error("Não é possível mover esta missão: o período de destino já tem 5 missões.", 400)

    sticker_recompensa_id = body.get("sticker_recompensa_id") or None
    if not _uuid_valido(sticker_recompensa_id):
        return _error("Sticker inválido. Selecione um sticker da lista.", 400)

    try:
        data_limite = _parse_data_br(body.get("data_limite"))
    except ValueError as e:
        return _error(str(e), 400)

    status, erro_status = _ler_status_missao(body)
    if erro_status:
        return _error(erro_status, 400)

    modalidade, erro_modalidade = _ler_modalidade_missao(body)
    if erro_modalidade:
        return _error(erro_modalidade, 400)

    dados = {
        "titulo": body.get("titulo"),
        "descricao": body.get("descricao"),
        "o_que_entregar": body.get("o_que_entregar"),
        "ordem": ordem,
        "xp_reward": int(body.get("xp_reward", 0) or 0),
        "sticker_recompensa_id": sticker_recompensa_id,
        "data_limite": data_limite,
        "periodo_id": periodo_id,
        "peso_nota": float(body.get("peso_nota", 1) or 1),
        "status": status,
        "modalidade": modalidade,
    }
    if anexo and anexo.filename:
        anexo_url, erro_anexo = _upload_anexo_geral(db, anexo, "missoes/")
        if erro_anexo:
            return _error(erro_anexo, 400)
        dados["anexo_url"] = anexo_url

    try:
        r = db.table("missoes").update(dados).eq("id", missao_id).execute()
        return _success(r.data[0] if r.data else None)
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/professor/salas/<sala_id>/missoes/<missao_id>", methods=["DELETE"])
@token_required
@professor_required
def excluir_missao(current_user, sala_id, missao_id):
    db = get_user_supabase()
    if not _missao_da_sala(db, missao_id, sala_id, current_user["id"]):
        return _error("Missão não encontrada ou sem permissão.", 404)
    try:
        db.table("missoes").delete().eq("id", missao_id).execute()
        return _success({"message": "Missão removida da trilha."})
    except Exception as e:
        return _error(str(e), 500)

# =============================================================================
# PROFESSOR — ALUNOS DA SALA
# =============================================================================
@app.route("/api/professor/salas/<sala_id>/alunos", methods=["POST"])
@token_required
@professor_required
def adicionar_aluno_sala(current_user, sala_id):
    db = get_user_supabase()
    if not _sala_do_professor(db, sala_id, current_user["id"]):
        return _error("Sala não encontrada ou sem permissão.", 404)

    body = request.get_json() or {}
    email_aluno = body.get("email", "").strip().lower()
    if not email_aluno:
        return _error("Informe o e-mail do aluno.")

    try:
        aluno_r = (
            db.table("perfis")
            .select("id, nome")
            .eq("email", email_aluno)
            .eq("role", "aluno")
            .execute()
        )
        if not aluno_r.data:
            return _error("Aluno não encontrado ou não possui conta de aluno.", 404)
        aluno = aluno_r.data[0]

        ja_tem = db.table("aluno_salas").select("sala_id").eq("aluno_id", aluno["id"]).execute()
        if ja_tem.data:
            return _error(f"O aluno '{aluno['nome']}' já está matriculado em outra sala.", 409)

        db.table("aluno_salas").insert({"aluno_id": aluno["id"], "sala_id": sala_id}).execute()
        return _success({"message": f"{aluno['nome']} adicionado à sala!"}, 201)
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/professor/salas/<sala_id>/alunos/<aluno_id>", methods=["DELETE"])
@token_required
@professor_required
def remover_aluno_sala(current_user, sala_id, aluno_id):
    db = get_user_supabase()
    if not _sala_do_professor(db, sala_id, current_user["id"]):
        return _error("Sala não encontrada ou sem permissão.", 404)
    try:
        db.table("aluno_salas").delete().eq("sala_id", sala_id).eq("aluno_id", aluno_id).execute()
        return _success({"message": "Aluno removido da sala."})
    except Exception as e:
        return _error(str(e), 500)


# =============================================================================
# PROFESSOR — EQUIPES
# =============================================================================
@app.route("/api/professor/salas/<sala_id>/equipes", methods=["POST"])
@token_required
@professor_required
def criar_equipe(current_user, sala_id):
    db = get_user_supabase()
    if not _sala_do_professor(db, sala_id, current_user["id"]):
        return _error("Sala não encontrada ou sem permissão.", 404)

    body = request.get_json() or {}
    nome = body.get("nome", "").strip()
    periodo_id = body.get("periodo_id", "").strip() if body.get("periodo_id") else ""
    if not nome:
        return _error("O nome da equipe não pode ser vazio.")
    if not periodo_id:
        return _error("Selecione um quadrimestre para criar a equipe.")
    if not _periodo_da_sala(db, periodo_id, sala_id, current_user["id"]):
        return _error("Quadrimestre inválido para esta sala.", 404)

    try:
        r = db.table("equipes").insert({
            "nome": nome, "sala_id": sala_id, "periodo_id": periodo_id,
        }).execute()
        return _success(r.data[0], 201)
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/professor/salas/<sala_id>/equipes/<equipe_id>", methods=["GET"])
@token_required
@professor_required
def detalhes_equipe(current_user, sala_id, equipe_id):
    db = get_user_supabase()
    equipe = _equipe_da_sala(db, equipe_id, sala_id, current_user["id"])
    if not equipe:
        return _error("Equipe não encontrada ou sem permissão.", 404)

    equipe_r = db.table("equipes").select("*, periodos(nome)").eq("id", equipe_id).execute()
    if equipe_r.data:
        equipe = equipe_r.data[0]

    membros_r = db.table("equipe_membros").select("perfis(id, nome, email)").eq("equipe_id", equipe_id).execute().data
    membros = [m["perfis"] for m in membros_r if m.get("perfis")]

    todos_r = db.table("aluno_salas").select("perfis(id, nome)").eq("sala_id", sala_id).execute().data
    todos_alunos = [item["perfis"] for item in todos_r if item.get("perfis")]

    periodo_id_equipe = equipe.get("periodo_id")
    q = db.table("equipes").select("id").eq("sala_id", sala_id)
    if periodo_id_equipe:
        q = q.eq("periodo_id", periodo_id_equipe)
    equipes_mesmo_periodo = q.execute().data
    ids_equipes_periodo = [e["id"] for e in equipes_mesmo_periodo]

    ids_em_equipe_periodo = set()
    if ids_equipes_periodo:
        m_r = db.table("equipe_membros").select("aluno_id").in_("equipe_id", ids_equipes_periodo).execute().data
        ids_em_equipe_periodo = {m["aluno_id"] for m in m_r}

    alunos_disponiveis = [a for a in todos_alunos if a["id"] not in ids_em_equipe_periodo]

    return _success({
        "equipe": equipe,
        "membros": membros,
        "alunos_disponiveis": alunos_disponiveis,
    })


@app.route("/api/professor/salas/<sala_id>/equipes/<equipe_id>", methods=["DELETE"])
@token_required
@professor_required
def excluir_equipe(current_user, sala_id, equipe_id):
    db = get_user_supabase()
    if not _equipe_da_sala(db, equipe_id, sala_id, current_user["id"]):
        return _error("Equipe não encontrada ou sem permissão.", 404)
    try:
        db.table("equipe_membros").delete().eq("equipe_id", equipe_id).execute()
        db.table("equipes").delete().eq("id", equipe_id).execute()
        return _success({"message": "Equipe removida."})
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/professor/salas/<sala_id>/equipes/<equipe_id>/membros", methods=["POST"])
@token_required
@professor_required
def adicionar_membro_equipe(current_user, sala_id, equipe_id):
    db = get_user_supabase()
    equipe = _equipe_da_sala(db, equipe_id, sala_id, current_user["id"])
    if not equipe:
        return _error("Equipe não encontrada ou sem permissão.", 404)

    body = request.get_json() or {}
    aluno_id = body.get("aluno_id")
    if not aluno_id:
        return _error("Informe o aluno.")

    matricula = (
        db.table("aluno_salas")
        .select("aluno_id")
        .eq("sala_id", sala_id)
        .eq("aluno_id", aluno_id)
        .execute()
    )
    if not matricula.data:
        return _error("Este aluno não está matriculado nesta sala.", 400)

    try:
        periodo_id_equipe = equipe.get("periodo_id")
        if periodo_id_equipe:
            equipes_periodo = (
                db.table("equipes")
                .select("id")
                .eq("sala_id", sala_id)
                .eq("periodo_id", periodo_id_equipe)
                .execute().data
            )
            ids_periodo = [e["id"] for e in equipes_periodo]
            if ids_periodo:
                ja_em_equipe = (
                    db.table("equipe_membros")
                    .select("equipe_id")
                    .eq("aluno_id", aluno_id)
                    .in_("equipe_id", ids_periodo)
                    .execute().data
                )
                if ja_em_equipe:
                    return _error("Este aluno já pertence a uma equipe neste quadrimestre.", 409)

        db.table("equipe_membros").insert({"equipe_id": equipe_id, "aluno_id": aluno_id}).execute()
        return _success({"message": "Aluno adicionado à equipe!"}, 201)
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/professor/salas/<sala_id>/equipes/<equipe_id>/membros/<aluno_id>", methods=["DELETE"])
@token_required
@professor_required
def remover_membro_equipe(current_user, sala_id, equipe_id, aluno_id):
    db = get_user_supabase()
    if not _equipe_da_sala(db, equipe_id, sala_id, current_user["id"]):
        return _error("Equipe não encontrada ou sem permissão.", 404)
    try:
        db.table("equipe_membros").delete().eq("equipe_id", equipe_id).eq("aluno_id", aluno_id).execute()
        return _success({"message": "Aluno removido da equipe."})
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/professor/salas/<sala_id>/equipes/<equipe_id>/tarefas", methods=["GET"])
@token_required
@professor_required
def tarefas_equipe_professor(current_user, sala_id, equipe_id):
    """Professor da sala SÓ VISUALIZA as tarefas da equipe (decisão de produto)."""
    db = get_user_supabase()
    if not _equipe_da_sala(db, equipe_id, sala_id, current_user["id"]):
        return _error("Equipe não encontrada ou sem permissão.", 404)
    tarefas = (
        db.table("equipe_tarefas")
        .select("*, responsavel:responsavel_id(id, nome)")
        .eq("equipe_id", equipe_id)
        .order("criado_em", desc=True)
        .execute().data
    )
    return _success({"tarefas": tarefas})


@app.route("/api/professor/salas/<sala_id>/equipes/<equipe_id>/avisos", methods=["GET"])
@token_required
@professor_required
def avisos_equipe_professor(current_user, sala_id, equipe_id):
    """Professor da sala SÓ VISUALIZA o mural de avisos da equipe (decisão de produto)."""
    db = get_user_supabase()
    if not _equipe_da_sala(db, equipe_id, sala_id, current_user["id"]):
        return _error("Equipe não encontrada ou sem permissão.", 404)
    avisos = (
        db.table("equipe_avisos")
        .select("*, autor:autor_id(id, nome)")
        .eq("equipe_id", equipe_id)
        .order("criado_em", desc=True)
        .execute().data
    )
    return _success({"avisos": avisos})


# =============================================================================
# ALUNO — EQUIPE (tarefas compartilhadas + mural de avisos)
# =============================================================================
@app.route("/api/aluno/equipe", methods=["GET"])
@token_required
def minha_equipe(current_user):
    """
    Equipe do aluno no período CORRENTE da sua sala (o período mais recente
    por data de criação — mesmo critério usado na trilha). Se o aluno não
    tem sala, ou não tem equipe nesse período, devolve equipe=null (não é
    erro: nem toda missão é de equipe).
    """
    db = get_user_supabase()
    aluno_id = current_user["id"]
    sala_id = _get_vinculo_aluno(db, aluno_id)
    if not sala_id:
        return _success({"equipe": None})

    periodo_atual = (
        db.table("periodos")
        .select("id")
        .eq("sala_id", sala_id)
        .order("criado_em", desc=True)
        .limit(1)
        .execute().data
    )
    periodo_id = periodo_atual[0]["id"] if periodo_atual else None

    equipe = _equipe_do_aluno_no_periodo(db, aluno_id, sala_id, periodo_id)
    return _success({"equipe": equipe})


def _validar_membro_equipe_aluno(db, equipe_id, aluno_id):
    """Helper comum às rotas de tarefas/avisos do aluno: aluno precisa ser membro da equipe."""
    if not _membro_da_equipe(db, equipe_id, aluno_id):
        return _error("Você não é membro desta equipe.", 403)
    return None


@app.route("/api/aluno/equipes/<equipe_id>/tarefas", methods=["GET"])
@token_required
def listar_tarefas_equipe(current_user, equipe_id):
    db = get_user_supabase()
    erro = _validar_membro_equipe_aluno(db, equipe_id, current_user["id"])
    if erro:
        return erro
    tarefas = (
        db.table("equipe_tarefas")
        .select("*, responsavel:responsavel_id(id, nome)")
        .eq("equipe_id", equipe_id)
        .order("criado_em", desc=True)
        .execute().data
    )
    return _success({"tarefas": tarefas})


@app.route("/api/aluno/equipes/<equipe_id>/tarefas", methods=["POST"])
@token_required
def criar_tarefa_equipe(current_user, equipe_id):
    """Qualquer MEMBRO da equipe pode criar uma tarefa (decisão de produto: sem hierarquia interna)."""
    db = get_user_supabase()
    aluno_id = current_user["id"]
    erro = _validar_membro_equipe_aluno(db, equipe_id, aluno_id)
    if erro:
        return erro

    body = request.get_json() or {}
    titulo = (body.get("titulo") or "").strip()
    if not titulo:
        return _error("O título da tarefa é obrigatório.")

    responsavel_id = body.get("responsavel_id") or None
    if responsavel_id and not _membro_da_equipe(db, equipe_id, responsavel_id):
        return _error("O responsável precisa ser um membro desta equipe.", 400)

    try:
        prazo = _parse_data_br(body.get("prazo"))
    except ValueError as e:
        return _error(str(e), 400)

    status = (body.get("status") or "pendente").strip().lower()
    if status not in ("pendente", "em_andamento", "concluida"):
        return _error("Status inválido. Use 'pendente', 'em_andamento' ou 'concluida'.", 400)

    try:
        r = db.table("equipe_tarefas").insert({
            "equipe_id": equipe_id,
            "titulo": titulo,
            "responsavel_id": responsavel_id,
            "prazo": prazo,
            "status": status,
            "criado_por": aluno_id,
        }).execute()

        if responsavel_id and responsavel_id != aluno_id:
            _criar_notificacao(
                db, responsavel_id,
                "Nova tarefa atribuída a você",
                f"{current_user['nome']} atribuiu a tarefa \"{titulo}\" a você.",
                link=f"/equipes/{equipe_id}/tarefas",
            )
        return _success(r.data[0], 201)
    except Exception as e:
        return _error(str(e), 500)


def _tarefa_da_equipe_do_aluno(db, tarefa_id, aluno_id):
    """Confirma que a tarefa existe e que o aluno é membro da equipe dona dela."""
    r = db.table("equipe_tarefas").select("*").eq("id", tarefa_id).execute()
    if not r.data:
        return None
    tarefa = r.data[0]
    if not _membro_da_equipe(db, tarefa["equipe_id"], aluno_id):
        return None
    return tarefa


@app.route("/api/aluno/tarefas/<tarefa_id>", methods=["PUT"])
@token_required
def editar_tarefa_equipe(current_user, tarefa_id):
    """Edita título/responsável/prazo/status. Qualquer membro da equipe pode editar (inclui concluir)."""
    db = get_user_supabase()
    tarefa = _tarefa_da_equipe_do_aluno(db, tarefa_id, current_user["id"])
    if not tarefa:
        return _error("Tarefa não encontrada ou sem permissão.", 404)

    body = request.get_json() or {}
    titulo = (body.get("titulo") or tarefa["titulo"]).strip()
    if not titulo:
        return _error("O título da tarefa é obrigatório.")

    responsavel_id = body.get("responsavel_id", tarefa.get("responsavel_id"))
    if responsavel_id and not _membro_da_equipe(db, tarefa["equipe_id"], responsavel_id):
        return _error("O responsável precisa ser um membro desta equipe.", 400)

    status = (body.get("status") or tarefa["status"]).strip().lower()
    if status not in ("pendente", "em_andamento", "concluida"):
        return _error("Status inválido. Use 'pendente', 'em_andamento' ou 'concluida'.", 400)

    try:
        prazo = _parse_data_br(body.get("prazo")) if "prazo" in body else tarefa.get("prazo")
    except ValueError as e:
        return _error(str(e), 400)

    try:
        r = (
            db.table("equipe_tarefas")
            .update({
                "titulo": titulo,
                "responsavel_id": responsavel_id,
                "prazo": prazo,
                "status": status,
                "atualizado_em": datetime.now(timezone.utc).isoformat(),
            })
            .eq("id", tarefa_id)
            .execute()
        )
        return _success(r.data[0] if r.data else None)
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/aluno/tarefas/<tarefa_id>", methods=["DELETE"])
@token_required
def excluir_tarefa_equipe(current_user, tarefa_id):
    db = get_user_supabase()
    tarefa = _tarefa_da_equipe_do_aluno(db, tarefa_id, current_user["id"])
    if not tarefa:
        return _error("Tarefa não encontrada ou sem permissão.", 404)
    try:
        db.table("equipe_tarefas").delete().eq("id", tarefa_id).execute()
        return _success({"message": "Tarefa removida."})
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/aluno/equipes/<equipe_id>/avisos", methods=["GET"])
@token_required
def listar_avisos_equipe(current_user, equipe_id):
    db = get_user_supabase()
    erro = _validar_membro_equipe_aluno(db, equipe_id, current_user["id"])
    if erro:
        return erro
    avisos = (
        db.table("equipe_avisos")
        .select("*, autor:autor_id(id, nome)")
        .eq("equipe_id", equipe_id)
        .order("criado_em", desc=True)
        .execute().data
    )
    return _success({"avisos": avisos})


@app.route("/api/aluno/equipes/<equipe_id>/avisos", methods=["POST"])
@token_required
def criar_aviso_equipe(current_user, equipe_id):
    """Qualquer membro da equipe pode publicar um aviso no mural."""
    db = get_user_supabase()
    aluno_id = current_user["id"]
    erro = _validar_membro_equipe_aluno(db, equipe_id, aluno_id)
    if erro:
        return erro

    body = request.get_json() or {}
    texto = (body.get("texto") or "").strip()
    if not texto:
        return _error("O texto do aviso é obrigatório.")

    try:
        r = db.table("equipe_avisos").insert({
            "equipe_id": equipe_id,
            "autor_id": aluno_id,
            "texto": texto,
        }).execute()
        return _success(r.data[0], 201)
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/aluno/avisos/<aviso_id>", methods=["PUT"])
@token_required
def editar_aviso_equipe(current_user, aviso_id):
    """Só o AUTOR do aviso pode editá-lo (decisão de produto)."""
    db = get_user_supabase()
    aluno_id = current_user["id"]

    r = db.table("equipe_avisos").select("*").eq("id", aviso_id).execute()
    if not r.data:
        return _error("Aviso não encontrado.", 404)
    aviso = r.data[0]
    if aviso["autor_id"] != aluno_id:
        return _error("Você só pode editar os próprios avisos.", 403)

    body = request.get_json() or {}
    texto = (body.get("texto") or "").strip()
    if not texto:
        return _error("O texto do aviso é obrigatório.")

    try:
        upd = (
            db.table("equipe_avisos")
            .update({"texto": texto, "atualizado_em": datetime.now(timezone.utc).isoformat()})
            .eq("id", aviso_id)
            .execute()
        )
        return _success(upd.data[0] if upd.data else None)
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/aluno/avisos/<aviso_id>", methods=["DELETE"])
@token_required
def excluir_aviso_equipe(current_user, aviso_id):
    """Só o AUTOR do aviso pode excluí-lo (decisão de produto)."""
    db = get_user_supabase()
    aluno_id = current_user["id"]

    r = db.table("equipe_avisos").select("autor_id").eq("id", aviso_id).execute()
    if not r.data:
        return _error("Aviso não encontrado.", 404)
    if r.data[0]["autor_id"] != aluno_id:
        return _error("Você só pode excluir os próprios avisos.", 403)

    try:
        db.table("equipe_avisos").delete().eq("id", aviso_id).execute()
        return _success({"message": "Aviso removido."})
    except Exception as e:
        return _error(str(e), 500)


# =============================================================================
# PROFESSOR — ENTREGAS / CORREÇÃO
# =============================================================================
@app.route("/api/professor/salas/<sala_id>/entregas", methods=["GET"])
@token_required
@professor_required
def listar_entregas(current_user, sala_id):
    db = get_user_supabase()
    if not _sala_do_professor(db, sala_id, current_user["id"]):
        return _error("Sala não encontrada ou sem permissão.", 404)

    filtro_missao = request.args.get("missao_id", "").strip()
    filtro_equipe = request.args.get("equipe_id", "").strip()
    filtro_periodo = request.args.get("periodo_id", "").strip()

    missoes_q = db.table("missoes").select("id, titulo, data_limite, periodo_id").eq("sala_id", sala_id)
    if filtro_periodo:
        missoes_q = missoes_q.eq("periodo_id", filtro_periodo)
    if filtro_missao:
        missoes_q = missoes_q.eq("id", filtro_missao)
    missoes_r = missoes_q.order("ordem").execute().data

    todas_missoes_r = db.table("missoes").select("id, titulo, periodo_id").eq("sala_id", sala_id).order("ordem").execute().data
    periodos_r = db.table("periodos").select("id, nome").eq("sala_id", sala_id).order("criado_em").execute().data
    equipes_r = db.table("equipes").select("id, nome, periodo_id").eq("sala_id", sala_id).order("nome").execute().data

    equipe_ids = [e["id"] for e in equipes_r]
    equipes_obj = {e["id"]: e for e in equipes_r}

    aluno_equipe_por_periodo = {}
    if equipe_ids:
        membros_r = db.table("equipe_membros").select("equipe_id, aluno_id").in_("equipe_id", equipe_ids).execute().data
        for m in membros_r:
            eq = equipes_obj.get(m["equipe_id"])
            if eq and eq.get("periodo_id"):
                aluno_equipe_por_periodo[(m["aluno_id"], eq["periodo_id"])] = eq

    missao_ids = [m["id"] for m in missoes_r]
    missoes_map = {m["id"]: m["titulo"] for m in todas_missoes_r}
    missao_periodo_map = {m["id"]: m.get("periodo_id") for m in todas_missoes_r}
    deadline_map = {m["id"]: m.get("data_limite") for m in todas_missoes_r}

    entregas = []
    if missao_ids:
        progressos = (
            db.table("progresso_missoes")
            .select("*, perfis(id, nome, email)")
            .in_("missao_id", missao_ids)
            .neq("status", "pendente")
            .order("entregue_em", desc=True)
            .execute().data
        )

        if filtro_equipe:
            membros_da_equipe = {
                m["aluno_id"] for m in
                db.table("equipe_membros").select("aluno_id").eq("equipe_id", filtro_equipe).execute().data
            }
            progressos = [p for p in progressos if p["aluno_id"] in membros_da_equipe]

        for p in progressos:
            periodo_da_miss = missao_periodo_map.get(p["missao_id"])
            equipe_obj = aluno_equipe_por_periodo.get((p["aluno_id"], periodo_da_miss))
            entregas.append({
                **p,
                "titulo_missao": missoes_map.get(p["missao_id"], "—"),
                "nome_equipe": equipe_obj["nome"] if equipe_obj else "Sem equipe",
                "data_limite": deadline_map.get(p["missao_id"]),
            })

    return _success({
        "entregas": entregas,
        "missoes": todas_missoes_r,
        "periodos": periodos_r,
        "equipes": equipes_r,
        "resumo": {
            "total": len(entregas),
            "pendentes": sum(1 for e in entregas if e["status"] == "entregue"),
            "corrigidas": sum(1 for e in entregas if e["status"] == "corrigido"),
        },
    })


@app.route("/api/professor/entregas/<progresso_id>", methods=["GET"])
@token_required
@professor_required
def ver_entrega(current_user, progresso_id):
    db = get_user_supabase()
    progresso = _progresso_da_sala_professor(db, progresso_id, current_user["id"])
    if not progresso:
        return _error("Entrega não encontrada ou sem permissão.", 404)

    sala_id = progresso["missoes"]["sala_id"]
    periodo_id_missao = progresso["missoes"].get("periodo_id")

    equipe = None
    membros_equipe = []
    if periodo_id_missao:
        equipes_r = (
            db.table("equipes")
            .select("id, nome")
            .eq("sala_id", sala_id)
            .eq("periodo_id", periodo_id_missao)
            .execute().data
        )
        ids_equipes = [e["id"] for e in equipes_r]
        equipes_map = {e["id"]: e for e in equipes_r}
        if ids_equipes:
            membro_r = (
                db.table("equipe_membros")
                .select("equipe_id")
                .eq("aluno_id", progresso["aluno_id"])
                .in_("equipe_id", ids_equipes)
                .execute().data
            )
            if membro_r:
                equipe_id = membro_r[0]["equipe_id"]
                equipe = equipes_map.get(equipe_id)
                membros_r = db.table("equipe_membros").select("perfis(nome)").eq("equipe_id", equipe_id).execute().data
                membros_equipe = [m["perfis"]["nome"] for m in membros_r if m.get("perfis")]

    # A autorização já foi validada acima (_progresso_da_sala_professor: a
    # missão pertence a uma sala deste professor). Por isso os anexos são lidos
    # com o client admin: se a policy de RLS de `progresso_missoes_anexos` não
    # liberar SELECT para o professor, o PostgREST NÃO dá erro — devolve lista
    # vazia, e a tela do professor fica sem nenhum anexo.
    cliente_anexos = supabase_admin or db
    anexos = (
        cliente_anexos.table("progresso_missoes_anexos")
        .select("id, url, nome_arquivo, criado_em")
        .eq("progresso_id", progresso_id)
        .order("criado_em")
        .execute().data
    ) or []

    # Compatibilidade: entregas antigas (ou em que só `url_entrega` foi
    # gravada) não têm linhas em progresso_missoes_anexos.
    if not anexos and progresso.get("url_entrega"):
        url_legado = progresso["url_entrega"]
        anexos = [{
            "id": None,
            "url": url_legado,
            "nome_arquivo": url_legado.rsplit("/", 1)[-1],
            "criado_em": progresso.get("entregue_em"),
        }]

    return _success({
        "progresso": progresso,
        "anexos": anexos,
        "equipe": equipe,
        "membros": membros_equipe,
        "sala_id": sala_id,
    })


def _conceder_sticker_se_houver(db, aluno_id: str, sticker_id):
    if not sticker_id:
        return
    ja_tem = (
        db.table("aluno_stickers")
        .select("sticker_id")
        .eq("aluno_id", aluno_id)
        .eq("sticker_id", sticker_id)
        .execute()
    )
    if not ja_tem.data:
        db.table("aluno_stickers").insert({"aluno_id": aluno_id, "sticker_id": sticker_id}).execute()


def _criar_notificacao(db, usuario_id: str, titulo: str, mensagem: str, link: str = None):
    """
    Cria uma notificação para `usuario_id` utilizando o client administrativo (service role)
    para evitar erros de Row Level Security (RLS) quando o sistema gera notificações entre usuários.
    """
    if not usuario_id:
        return
    try:
        if supabase_admin:
            supabase_admin.table("notificacoes").insert({
                "usuario_id": usuario_id,
                "titulo": titulo,
                "mensagem": mensagem,
                "link": link,
            }).execute()
    except Exception as e:
        print(f"⚠️  Falha ao criar notificação (usuario_id={usuario_id}): {e}")

@app.route("/api/professor/entregas/<progresso_id>/corrigir", methods=["POST"])
@token_required
@professor_required
def corrigir_entrega(current_user, progresso_id):
    """
    Corrige uma entrega. Se a entrega pertence a uma missão de equipe
    (progresso.equipe_id preenchido), a MESMA nota e feedback são aplicados
    a TODOS os membros da equipe (cada um com sua própria linha em
    progresso_missoes, todas marcadas nota_origem='equipe') — é o
    lançamento "em grupo" pedido: todos recebem a mesma nota de uma vez,
    mas o professor pode depois ajustar a nota de um aluno específico via
    PATCH /api/professor/entregas/<id>/nota-individual, sem afetar os
    demais.
    """
    db = get_user_supabase()
    progresso = _progresso_da_sala_professor(db, progresso_id, current_user["id"])
    if not progresso:
        return _error("Entrega não encontrada ou sem permissão.", 404)

    body = request.get_json() or {}
    try:
        nota = float(body.get("nota", ""))
        if not (0 <= nota <= 10):
            raise ValueError()
    except (ValueError, TypeError):
        return _error("Nota inválida. Informe um número entre 0 e 10.")

    feedback = body.get("feedback_professor", "").strip()
    sticker_id = progresso["missoes"].get("sticker_recompensa_id")
    equipe_id = progresso.get("equipe_id")

    try:
        dados_correcao = {
            "nota": nota,
            "comentario_professor": feedback,
            "status": "corrigido",
            "validada_professor": True,
            "nota_origem": "equipe" if equipe_id else "individual",
        }

        if equipe_id:
            upd = (
                db.table("progresso_missoes")
                .update(dados_correcao)
                .eq("missao_id", progresso["missao_id"])
                .eq("equipe_id", equipe_id)
                .execute()
            )
            if not upd.data:
                return _error("Não foi possível corrigir esta entrega.", 403)
            for linha in upd.data:
                _conceder_sticker_se_houver(db, linha["aluno_id"], sticker_id)
                _criar_notificacao(
                    db, linha["aluno_id"],
                    "Sua missão foi corrigida!",
                    f"\"{progresso['missoes']['titulo']}\" recebeu nota {nota:.1f}.",
                    link=f"/missoes/{progresso['missao_id']}",
                )
            return _success({
                "message": f"Entrega corrigida! Nota lançada para os {len(upd.data)} membros da equipe.",
                "membros_afetados": len(upd.data),
            })

        upd = (
            db.table("progresso_missoes")
            .update(dados_correcao)
            .eq("id", progresso_id)
            .execute()
        )
        if not upd.data:
            return _error("Não foi possível corrigir esta entrega.", 403)

        _conceder_sticker_se_houver(db, progresso["aluno_id"], sticker_id)
        _criar_notificacao(
            db, progresso["aluno_id"],
            "Sua missão foi corrigida!",
            f"\"{progresso['missoes']['titulo']}\" recebeu nota {nota:.1f}.",
            link=f"/missoes/{progresso['missao_id']}",
        )
        return _success({"message": "Entrega corrigida e nota lançada!"})
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/professor/entregas/<progresso_id>/nota-individual", methods=["PATCH"])
@token_required
@professor_required
def corrigir_nota_individual(current_user, progresso_id):
    """
    Sobrescreve a nota/feedback de UM aluno específico, sem afetar os
    demais membros da equipe (mesmo quando a entrega original foi lançada
    em grupo por corrigir_entrega). Marca nota_origem='individual' nesta
    linha, para o front poder sinalizar "nota ajustada manualmente" na UI.

    Só funciona em entregas já corrigidas (validada_professor=True) — para
    a primeira correção, use POST .../corrigir (em grupo ou individual,
    conforme a modalidade da missão).
    """
    db = get_user_supabase()
    progresso = _progresso_da_sala_professor(db, progresso_id, current_user["id"])
    if not progresso:
        return _error("Entrega não encontrada ou sem permissão.", 404)

    if not progresso.get("validada_professor"):
        return _error("Esta entrega ainda não foi corrigida. Use a correção normal primeiro.", 409)

    body = request.get_json() or {}
    try:
        nota = float(body.get("nota", ""))
        if not (0 <= nota <= 10):
            raise ValueError()
    except (ValueError, TypeError):
        return _error("Nota inválida. Informe um número entre 0 e 10.")

    feedback = body.get("feedback_professor")

    dados = {"nota": nota, "nota_origem": "individual"}
    if feedback is not None:
        dados["comentario_professor"] = feedback.strip()

    try:
        upd = db.table("progresso_missoes").update(dados).eq("id", progresso_id).execute()
        if not upd.data:
            return _error("Não foi possível ajustar esta nota.", 403)
        return _success({"message": "Nota individual ajustada.", "progresso": upd.data[0]})
    except Exception as e:
        return _error(str(e), 500)


# =============================================================================
# PROFESSOR — PAUTA / DESEMPENHO
# =============================================================================
@app.route("/api/professor/salas/<sala_id>/pauta", methods=["GET"])
@token_required
@professor_required
def pauta(current_user, sala_id):
    """
    Pauta reescrita conforme as decisões da Maya (Decisões 1, 4, 6, 7):
      - Fórmula oficial: média final = média_atividades × participação_atividades
        + média_provas_ponderada × participação_provas (por período).
      - Treino nunca entra em nenhuma média oficial (fica em media_treinos,
        separado) — Decisão 2.
      - Prova avaliativa sem resultado contável fica de fora do cálculo
        (nunca vira zero sozinha) e marca media_provisoria=True — Decisão 4.
      - Considera só a tentativa "vigente" de cada prova (ignora qualquer
        tentativa com status='substituida') — Decisão 7.
      - Continua lendo quiz_progress (histórico legado) só para o par
        aluno/quiz que não tem nenhuma linha em quiz_tentativa, para não
        perder notas de antes desta migração.
    """
    db = get_user_supabase()
    if not _sala_do_professor(db, sala_id, current_user["id"]):
        return _error("Sala não encontrada ou sem permissão.", 404)

    periodo_id = request.args.get("periodo_id")

    periodos = (
        db.table("periodos")
        .select("id, nome, meta_missoes, participacao_atividades, participacao_provas")
        .eq("sala_id", sala_id)
        .order("criado_em")
        .execute().data
    )
    participacao_idx = {p["id"]: p for p in periodos}

    q_missoes = db.table("missoes").select("id, titulo, peso_nota, ordem, periodo_id").eq("sala_id", sala_id).eq("status", "publicada")
    if periodo_id:
        q_missoes = q_missoes.eq("periodo_id", periodo_id)
    missoes = q_missoes.order("ordem").execute().data

    q_quiz = db.table("quiz").select("id, titulo, periodo_id, tipo, peso, publicado_em").eq("sala_id", sala_id)
    if periodo_id:
        q_quiz = q_quiz.eq("periodo_id", periodo_id)
    quizzes = q_quiz.order("criado_em").execute().data

    quizzes_avaliativos = [q for q in quizzes if q.get("tipo", "avaliativo") == "avaliativo" and q.get("publicado_em")]
    quizzes_treino = [q for q in quizzes if q.get("tipo") == "treino"]

    alunos_r = db.table("aluno_salas").select("perfis(id, nome)").eq("sala_id", sala_id).execute().data
    alunos = [item["perfis"] for item in alunos_r if item.get("perfis")]

    missao_ids = [m["id"] for m in missoes]
    progressos = (
        db.table("progresso_missoes").select("*").in_("missao_id", missao_ids).execute().data
        if missao_ids else []
    )

    quiz_ids = [q["id"] for q in quizzes]

    # Tentativas "vigentes" (nunca 'substituida') — a mais recente de cada
    # aluno/quiz é a que vale (Decisão 7).
    todas_tentativas = (
        db.table("quiz_tentativa")
        .select("aluno_id, quiz_id, status, nota, criado_em")
        .in_("quiz_id", quiz_ids)
        .neq("status", "substituida")
        .order("criado_em", desc=True)
        .execute().data
        if quiz_ids else []
    )
    tentativa_vigente_idx = {}
    for t in todas_tentativas:
        chave = (t["aluno_id"], t["quiz_id"])
        if chave not in tentativa_vigente_idx:  # já ordenado desc -> primeira é a mais recente
            tentativa_vigente_idx[chave] = t

    # Histórico legado: só para pares aluno/quiz sem nenhuma linha em
    # quiz_tentativa (evita contar nota duas vezes).
    quiz_progressos = (
        db.table("quiz_progress")
        .select("aluno_id, quiz_id, score")
        .in_("quiz_id", quiz_ids)
        .execute().data
        if quiz_ids else []
    )
    qprog_idx = {
        (qp["aluno_id"], qp["quiz_id"]): qp
        for qp in quiz_progressos
        if (qp["aluno_id"], qp["quiz_id"]) not in tentativa_vigente_idx
    }

    aluno_equipe_map = _build_equipe_map_periodo(db, sala_id, periodo_id)

    def _resultado_do_quiz(aluno_id, quiz_id):
        """
        Retorna (nota_0_a_10, contavel, pendente_de_decisao) para este
        aluno/quiz:
          - contavel=True  -> entra na média (finalizada, ou ausencia_justificada
            com nota explícita atribuída pelo professor)
          - contavel=False -> fora do cálculo
          - pendente_de_decisao=True -> precisa de ação do professor,
            torna a média do aluno "provisória" (Decisão 4)
        """
        chave = (aluno_id, quiz_id)
        t = tentativa_vigente_idx.get(chave)
        if t:
            if t["status"] == "finalizada" and t.get("nota") is not None:
                return round(t["nota"] / 10, 2), True, False
            if t["status"] == "ausencia_justificada":
                nota = t.get("nota")
                if nota is not None:  # professor atribuiu zero explicitamente
                    return round(nota / 10, 2), True, False
                return None, False, False  # justificada sem nota: fora do cálculo, não é pendência
            # em_andamento / expirada / pendente_incidente: ainda sem resultado
            return None, False, True
        qp = qprog_idx.get(chave)
        if qp:
            return round(qp["score"] / 10, 1), True, False
        # Nenhuma tentativa em lugar nenhum: pendente (Decisão 4)
        return None, False, True

    def _participacao(periodo_id_do_item):
        p = participacao_idx.get(periodo_id_do_item)
        if not p:
            return 70.0, 30.0  # fallback só se o período não for encontrado
        return float(p["participacao_atividades"]), float(p["participacao_provas"])

    pauta_data = []
    for aluno in alunos:
        aid = aluno["id"]

        # --- Atividades (missões), agrupadas por período -----------------
        notas = {}
        soma_m_por_periodo = {}
        peso_m_por_periodo = {}
        for m in missoes:
            prog = next((p for p in progressos if p["aluno_id"] == aid and p["missao_id"] == m["id"]), None)
            nota = prog["nota"] if prog and prog.get("nota") is not None else None
            notas[m["id"]] = {"nota": nota, "nota_origem": prog.get("nota_origem") if prog else None}
            if nota is not None:
                peso = float(m.get("peso_nota") or 1)
                pid = m.get("periodo_id")
                soma_m_por_periodo[pid] = soma_m_por_periodo.get(pid, 0) + nota * peso
                peso_m_por_periodo[pid] = peso_m_por_periodo.get(pid, 0) + peso

        # --- Provas avaliativas, agrupadas por período --------------------
        quiz_notas = {}
        soma_q_por_periodo = {}
        peso_q_por_periodo = {}
        algum_pendente = False
        for q in quizzes_avaliativos:
            nota_q, contavel, pendente = _resultado_do_quiz(aid, q["id"])
            quiz_notas[q["id"]] = {"nota": nota_q, "pendente": pendente}
            if pendente:
                algum_pendente = True
            if contavel and nota_q is not None:
                peso = float(q.get("peso") or 1)
                pid = q.get("periodo_id")
                soma_q_por_periodo[pid] = soma_q_por_periodo.get(pid, 0) + nota_q * peso
                peso_q_por_periodo[pid] = peso_q_por_periodo.get(pid, 0) + peso

        # --- Treinos: nunca entram em média, só referência (Decisão 2) ----
        treino_notas = {}
        for q in quizzes_treino:
            nota_t, _, _ = _resultado_do_quiz(aid, q["id"])
            treino_notas[q["id"]] = nota_t
        notas_treino_validas = [n for n in treino_notas.values() if n is not None]
        media_treinos = (
            round(sum(notas_treino_validas) / len(notas_treino_validas), 2)
            if notas_treino_validas else None
        )

        # --- Combina por período usando a fórmula da Maya ------------------
        todos_periodos_envolvidos = set(soma_m_por_periodo) | set(soma_q_por_periodo)
        if periodo_id:
            pid = periodo_id
            media_m = (soma_m_por_periodo.get(pid, 0) / peso_m_por_periodo[pid]) if peso_m_por_periodo.get(pid) else None
            media_q = (soma_q_por_periodo.get(pid, 0) / peso_q_por_periodo[pid]) if peso_q_por_periodo.get(pid) else None
            part_ativ, part_provas = _participacao(pid)
            media_final = _combinar_media_final(media_m, media_q, part_ativ, part_provas)
        else:
            # Pauta da sala inteira (vários períodos): média simples entre
            # as médias finais de cada período com dado — evita combinar
            # participações diferentes de períodos distintos numa só conta.
            medias_finais_por_periodo = []
            for pid in todos_periodos_envolvidos:
                media_m = (soma_m_por_periodo.get(pid, 0) / peso_m_por_periodo[pid]) if peso_m_por_periodo.get(pid) else None
                media_q = (soma_q_por_periodo.get(pid, 0) / peso_q_por_periodo[pid]) if peso_q_por_periodo.get(pid) else None
                part_ativ, part_provas = _participacao(pid)
                mf = _combinar_media_final(media_m, media_q, part_ativ, part_provas)
                if mf is not None:
                    medias_finais_por_periodo.append(mf)
            media_final = (
                round(sum(medias_finais_por_periodo) / len(medias_finais_por_periodo), 2)
                if medias_finais_por_periodo else None
            )

        media_missoes_exib = (
            round(sum(soma_m_por_periodo.values()) / sum(peso_m_por_periodo.values()), 2)
            if peso_m_por_periodo and sum(peso_m_por_periodo.values()) > 0 else None
        )
        media_quizzes_exib = (
            round(sum(soma_q_por_periodo.values()) / sum(peso_q_por_periodo.values()), 2)
            if peso_q_por_periodo and sum(peso_q_por_periodo.values()) > 0 else None
        )

        pauta_data.append({
            "aluno": aluno,
            "notas": notas,
            "quiz_notas": quiz_notas,
            "treino_notas": treino_notas,
            "media_missoes": media_missoes_exib,
            "media_quizzes": media_quizzes_exib,
            "media_treinos": media_treinos,
            "media": media_final,
            "media_provisoria": algum_pendente,  # Decisão 4
            "equipe_nome": aluno_equipe_map.get(aid, "—"),
        })

    return _success({
        "pauta_data": pauta_data,
        "missoes": missoes,
        "quizzes": quizzes_avaliativos,
        "quizzes_treino": quizzes_treino,
        "periodos": periodos,
    })


def _combinar_media_final(media_atividades, media_provas, participacao_atividades, participacao_provas):
    """
    Fórmula da Maya (Decisão 1):
      média final = média_atividades × participação_atividades
                  + média_provas × participação_provas
    (participações em %, somando 100 — garantido por constraint no banco)

    Se faltar uma das duas médias, usa só a parte disponível (evita que a
    média despenque artificialmente só porque um grupo ainda não tem
    nenhum lançamento).
    """
    pa = participacao_atividades / 100
    pp = participacao_provas / 100

    if media_atividades is not None and media_provas is not None:
        return round(media_atividades * pa + media_provas * pp, 2)
    if media_atividades is not None:
        return round(media_atividades, 2)
    if media_provas is not None:
        return round(media_provas, 2)
    return None


@app.route("/api/professor/salas/<sala_id>/periodos/<periodo_id>/participacao", methods=["PATCH"])
@token_required
@professor_required
def definir_participacao_periodo(current_user, sala_id, periodo_id):
    """
    Define a participação (%) de atividades e provas na média final deste
    período (Decisão 1). Os dois valores precisam somar 100. Bloqueado
    pelo banco (trigger) se já existir prova publicada neste período.
    """
    db = get_user_supabase()
    if not _periodo_da_sala(db, periodo_id, sala_id, current_user["id"]):
        return _error("Período não encontrado nesta sala.", 404)

    body = request.get_json(silent=True) or {}
    try:
        part_ativ = float(body.get("participacao_atividades"))
        part_provas = float(body.get("participacao_provas"))
    except (TypeError, ValueError):
        return _error("Informe participacao_atividades e participacao_provas como números.", 400)

    if round(part_ativ + part_provas, 2) != 100:
        return _error("A soma de participacao_atividades e participacao_provas precisa ser 100.", 400)
    if part_ativ < 0 or part_provas < 0:
        return _error("Os percentuais não podem ser negativos.", 400)

    try:
        upd = (
            db.table("periodos")
            .update({"participacao_atividades": part_ativ, "participacao_provas": part_provas})
            .eq("id", periodo_id)
            .eq("sala_id", sala_id)
            .execute()
        )
        if not upd.data:
            return _error("Não foi possível atualizar a participação.", 500)
        return _success({"message": "Participação atualizada.", "periodo": upd.data[0]})
    except Exception as e:
        if "check_violation" in str(e).lower() or "participação" in str(e).lower():
            return _error(
                "Não é possível alterar a participação: já existe prova publicada neste período.",
                409,
            )
        app.logger.exception("Erro ao definir participação do período.")
        return _error("Não foi possível atualizar a participação. Tente novamente.", 500)


# =============================================================================
# PROFESSOR — QUIZZES
# =============================================================================
def _normalizar_perguntas_quiz(perguntas):
    """
    Valida e normaliza as perguntas recebidas pelo endpoint.

    Aceita dois formatos:

    1. Formato produzido pelo Gemini:
       {
           "pergunta": "...",
           "opcoes": ["A", "B", "C", "D"],
           "resposta_correta": "A"
       }

    2. Formato compatível com as colunas do banco:
       {
           "question": "...",
           "option_a": "...",
           "option_b": "...",
           "option_c": "...",
           "option_d": "...",
           "correct_answer": "a"
       }

    Retorna (perguntas_normalizadas, None) ou (None, mensagem_erro).
    """

    if not isinstance(perguntas, list) or not perguntas:
        return None, "O questionário precisa possuir pelo menos uma pergunta."

    normalizadas = []
    ordens_utilizadas = set()

    letras = ("a", "b", "c", "d")

    for indice, item in enumerate(perguntas, start=1):

        if not isinstance(item, dict):
            return None, f"A pergunta {indice} possui formato inválido."

        enunciado = item.get("question", item.get("pergunta"))

        if not isinstance(enunciado, str) or not enunciado.strip():
            return None, f"O enunciado da pergunta {indice} é obrigatório."

        if "options" in item or "opcoes" in item:

            alternativas = item.get("options", item.get("opcoes"))

        else:

            alternativas = [
                item.get("option_a"),
                item.get("option_b"),
                item.get("option_c"),
                item.get("option_d")
            ]

        if not isinstance(alternativas, list) or len(alternativas) != 4:
            return None, (
                f"A pergunta {indice} precisa possuir exatamente "
                "quatro alternativas."
            )

        alternativas_normalizadas = []

        for alternativa in alternativas:

            if not isinstance(alternativa, str) or not alternativa.strip():
                return None, (
                    f"Todas as alternativas da pergunta {indice} "
                    "precisam ser preenchidas."
                )

            alternativas_normalizadas.append(alternativa.strip())

        resposta_raw = item.get(
            "correct_answer",
            item.get("resposta_correta")
        )

        if not isinstance(resposta_raw, str) or not resposta_raw.strip():
            return None, (
                f"A resposta correta da pergunta {indice} é obrigatória."
            )

        resposta_original = resposta_raw.strip()
        resposta = resposta_original.lower()

        if resposta not in letras:

            correspondencias = [
                posicao
                for posicao, alternativa in enumerate(alternativas_normalizadas)
                if alternativa.casefold() == resposta_original.casefold()
            ]

            if len(correspondencias) != 1:
                return None, (
                    f"A resposta correta da pergunta {indice} deve "
                    "corresponder a A, B, C ou D, ou ao texto de uma "
                    "única alternativa."
                )

            resposta = letras[correspondencias[0]]

        ordem_raw = item.get("ordem", indice)

        if isinstance(ordem_raw, bool):
            return None, f"A ordem da pergunta {indice} é inválida."

        try:
            ordem = int(ordem_raw)
        except (ValueError, TypeError):
            return None, f"A ordem da pergunta {indice} é inválida."

        if ordem < 1 or ordem in ordens_utilizadas:
            return None, (
                f"A ordem {ordem} é inválida ou já está sendo utilizada."
            )

        ordens_utilizadas.add(ordem)

        normalizadas.append({
            "question": enunciado.strip(),
            "option_a": alternativas_normalizadas[0],
            "option_b": alternativas_normalizadas[1],
            "option_c": alternativas_normalizadas[2],
            "option_d": alternativas_normalizadas[3],
            "correct_answer": resposta,
            "ordem": ordem
        })

    return normalizadas, None

# =============================================================================
# PROFESSOR — LISTAR QUIZZES DE UMA TURMA
# GET /api/professor/salas/<sala_id>/quizzes
# =============================================================================

@app.route(
    "/api/professor/salas/<sala_id>/quizzes",
    methods=["GET"]
)
@token_required
@professor_required
def listar_quizzes_sala(current_user, sala_id):

    db = get_user_supabase()
    professor_id = current_user["id"]

    # Validar identificador da sala
    if not _uuid_valido(sala_id):
        return _error("ID da sala inválido.", 400)

    # Verificar se a sala pertence ao professor
    sala = _sala_do_professor(
        db,
        sala_id,
        professor_id
    )

    if not sala:
        return _error(
            "Sala não encontrada ou sem permissão.",
            404
        )

    try:
        # Consultar quizzes da sala
        query = (
            db.table("quiz")
            .select("*")
            .eq("sala_id", sala_id)
        )

        # Filtro por período/semestre
        periodo_id = request.args.get("periodo_id")

        if periodo_id:
            if not _uuid_valido(periodo_id):
                return _error("ID do período inválido.", 400)

            query = query.eq("periodo_id", periodo_id)

        # Pesquisa pelo título
        busca = (
            request.args.get("busca")
            or request.args.get("search")
            or request.args.get("q")
            or ""
        ).strip()

        if busca:
            query = query.ilike(
                "titulo",
                f"%{busca}%"
            )

        # Ordenar pelos mais recentes
        quizzes = (
            query
            .order("criado_em", desc=True)
            .execute()
            .data or []
        )

        # Contabilizar perguntas de cada quiz
        quiz_ids = [
            quiz["id"]
            for quiz in quizzes
        ]

        contagem_perguntas = {}

        if quiz_ids:

            perguntas = (
                db.table("question")
                .select("quiz_id")
                .in_("quiz_id", quiz_ids)
                .execute()
                .data or []
            )

            for pergunta in perguntas:

                quiz_id = pergunta["quiz_id"]

                contagem_perguntas[quiz_id] = (
                    contagem_perguntas.get(quiz_id, 0) + 1
                )

        # Adicionar quantidade de perguntas à resposta
        for quiz in quizzes:

            quiz["total_perguntas"] = contagem_perguntas.get(
                quiz["id"],
                0
            )

        return _success({
            "quizzes": quizzes,
            "total": len(quizzes)
        })

    except Exception:

        app.logger.exception(
            "Erro ao consultar quizzes da turma."
        )

        return _error(
            "Não foi possível consultar os quizzes.",
            500
        )


@app.route("/api/professor/salas/<sala_id>/quizzes", methods=["POST"])
@token_required
@professor_required
def criar_quiz(current_user, sala_id):

    db = get_user_supabase()

    if not _uuid_valido(sala_id):
        return _error("ID da sala inválido.", 400)

    sala = _sala_do_professor(
        db,
        sala_id,
        current_user["id"]
    )

    if not sala:
        return _error("Sala não encontrada ou sem permissão.", 404)

    body = request.get_json(silent=True)

    if not isinstance(body, dict):
        return _error("Envie os dados do questionário em formato JSON.", 400)

    titulo_raw = body.get("titulo")

    if not isinstance(titulo_raw, str) or not titulo_raw.strip():
        return _error("O título do questionário é obrigatório.", 400)

    titulo = titulo_raw.strip()

    descricao_raw = body.get("descricao")

    if descricao_raw is not None and not isinstance(descricao_raw, str):
        return _error("A descrição precisa ser um texto.", 400)

    descricao = descricao_raw.strip() or None if descricao_raw else None

    dificuldade = body.get("dificuldade", "medio")

    dificuldades_validas = {
        "facil",
        "medio",
        "dificil"
    }

    if not isinstance(dificuldade, str):
        return _error("Dificuldade inválida.", 400)

    dificuldade = dificuldade.strip().lower()

    if dificuldade not in dificuldades_validas:
        return _error(
            "Dificuldade inválida. Utilize facil, medio ou dificil.",
            400
        )

    xp_raw = body.get("xp_reward", 0)

    if isinstance(xp_raw, bool):
        return _error("A recompensa de XP precisa ser um número inteiro.", 400)

    try:
        xp_reward = int(xp_raw)
    except (ValueError, TypeError):
        return _error("A recompensa de XP precisa ser um número inteiro.", 400)

    if isinstance(xp_raw, float) and not xp_raw.is_integer():
        return _error("A recompensa de XP precisa ser um número inteiro.", 400)

    if xp_reward < 0:
        return _error("A recompensa de XP não pode ser negativa.", 400)

    periodo_id = body.get("periodo_id") or None

    if not _uuid_valido(periodo_id):
        return _error("ID do período inválido.", 400)

    if periodo_id and not _periodo_da_sala(
        db,
        periodo_id,
        sala_id,
        current_user["id"]
    ):
        return _error("Período não encontrado nesta sala.", 404)

    missao_id = body.get("missao_id") or None

    if not _uuid_valido(missao_id):
        return _error("ID da missão inválido.", 400)

    if missao_id and not _missao_da_sala(
        db,
        missao_id,
        sala_id,
        current_user["id"]
    ):
        return _error("Missão não encontrada nesta sala.", 404)

    sticker_reward_id = body.get("sticker_reward_id") or None

    if not _uuid_valido(sticker_reward_id):
        return _error("ID do sticker de recompensa inválido.", 400)

    # --- NOVO: tipo (treino | avaliativo) ---------------------------------
    tipo = body.get("tipo", "avaliativo")
    if not isinstance(tipo, str) or tipo.strip().lower() not in ("treino", "avaliativo"):
        return _error("Tipo inválido. Utilize 'treino' ou 'avaliativo'.", 400)
    tipo = tipo.strip().lower()

    # --- NOVO: peso (peso individual desta prova dentro do grupo de provas) -
    peso_raw = body.get("peso", 1)
    try:
        peso = float(peso_raw)
    except (ValueError, TypeError):
        return _error("O peso precisa ser um número.", 400)
    if peso <= 0:
        return _error("O peso precisa ser maior que zero.", 400)

    # --- NOVO: duração opcional em minutos (None = sem limite) -------------
    duracao_raw = body.get("duracao_minutos")
    duracao_minutos = None
    if duracao_raw not in (None, ""):
        try:
            duracao_minutos = int(duracao_raw)
        except (ValueError, TypeError):
            return _error("A duração precisa ser um número inteiro de minutos.", 400)
        if duracao_minutos <= 0:
            return _error("A duração precisa ser maior que zero.", 400)

    # --- NOVO: encerrar ao sair da guia (Decisão 10: desativado por padrão) -
    encerrar_ao_sair_guia = bool(body.get("encerrar_ao_sair_guia", False))

    # --- NOVO: tentativas permitidas -----------------------------------------
    # Decisão 6: treino = ilimitado (None); avaliativo = sempre 1 (uma nova
    # tentativa de prova só nasce via autorização do professor).
    if tipo == "treino":
        tentativas_permitidas = None
    else:
        tentativas_permitidas = 1

    # --- NOVO: política de revisão (Decisão 8: ao finalizar a própria tentativa)
    politica_revisao = body.get("politica_revisao", "ao_finalizar")
    if politica_revisao not in ("ao_finalizar", "apos_janela"):
        return _error("Política de revisão inválida.", 400)

    # --- NOVO: janela de aplicação opcional (Decisão 11) ---------------------
    janela_abre_em = body.get("janela_abre_em") or None
    janela_fecha_em = body.get("janela_fecha_em") or None
    if janela_abre_em and janela_fecha_em:
        inicio = _parse_dt(janela_abre_em)
        fim = _parse_dt(janela_fecha_em)
        if not inicio or not fim:
            return _error("Datas de janela inválidas.", 400)
        if fim <= inicio:
            return _error("O fim da janela precisa ser depois do início.", 400)

    perguntas, erro_perguntas = _normalizar_perguntas_quiz(
        body.get("perguntas")
    )

    if erro_perguntas:
        return _error(erro_perguntas, 400)

    quiz_id_criado = None

    try:

        dados_quiz = {
            "sala_id": sala_id,
            "titulo": titulo,
            "descricao": descricao,
            "dificuldade": dificuldade,
            "xp_reward": xp_reward,
            "sticker_reward_id": sticker_reward_id,
            "periodo_id": periodo_id,
            "missao_id": missao_id,
            # --- NOVO ---
            "tipo": tipo,
            "peso": peso,
            "duracao_minutos": duracao_minutos,
            "encerrar_ao_sair_guia": encerrar_ao_sair_guia,
            "tentativas_permitidas": tentativas_permitidas,
            "politica_revisao": politica_revisao,
            "janela_abre_em": janela_abre_em,
            "janela_fecha_em": janela_fecha_em,
            "publicado_em": None,  # nasce em rascunho — publicar é ação separada
        }

        quiz_r = (
            db.table("quiz")
            .insert(dados_quiz)
            .execute()
        )

        if not quiz_r.data:
            raise RuntimeError("O banco não retornou o questionário criado.")

        quiz_criado = quiz_r.data[0]
        quiz_id_criado = quiz_criado["id"]

        perguntas_para_inserir = [
            {
                **pergunta,
                "quiz_id": quiz_id_criado
            }
            for pergunta in perguntas
        ]

        perguntas_r = (
            db.table("question")
            .insert(perguntas_para_inserir)
            .execute()
        )

        perguntas_salvas = perguntas_r.data or []

        if len(perguntas_salvas) != len(perguntas_para_inserir):
            raise RuntimeError(
                "Nem todas as perguntas foram salvas no banco."
            )

        return _success({
            "message": "Questionário criado com sucesso.",
            "quiz": quiz_criado,
            "perguntas": perguntas_salvas,
            "total_perguntas": len(perguntas_salvas)
        }, 201)

    except Exception:
        if quiz_id_criado:

            try:
                (
                    db.table("quiz")
                    .delete()
                    .eq("id", quiz_id_criado)
                    .eq("sala_id", sala_id)
                    .execute()
                )

            except Exception:
                app.logger.exception(
                    "Falha ao desfazer a criação parcial do quiz."
                )

        app.logger.exception("Erro ao criar questionário.")

        return _error(
            "Não foi possível criar o questionário. Verifique os dados e tente novamente.",
            500
        )

# -----------------------------------------------------------------------------
# PROFESSOR — ABRIR UM QUIZ PARA EDIÇÃO
# GET /api/professor/salas/<sala_id>/quizzes/<quiz_id>
# Devolve o quiz com todas as perguntas (COM gabarito/resposta_correta,
# diferente da rota do aluno) para preencher o formulário de edição.
# -----------------------------------------------------------------------------
@app.route("/api/professor/salas/<sala_id>/quizzes/<quiz_id>", methods=["GET"])
@token_required
@professor_required
def ver_quiz_professor(current_user, sala_id, quiz_id):

    db = get_user_supabase()
    professor_id = current_user["id"]

    if not _uuid_valido(sala_id) or not _uuid_valido(quiz_id):
        return _error("ID da sala ou do questionário inválido.", 400)

    if not _sala_do_professor(db, sala_id, professor_id):
        return _error("Sala não encontrada ou sem permissão.", 404)

    quiz_r = (
        db.table("quiz")
        .select("*")
        .eq("id", quiz_id)
        .eq("sala_id", sala_id)
        .execute()
    )

    if not quiz_r.data:
        return _error("Questionário não encontrado nesta sala.", 404)

    quiz = quiz_r.data[0]

    try:
        perguntas = (
            db.table("question")
            .select("*")
            .eq("quiz_id", quiz_id)
            .order("ordem")
            .execute()
            .data or []
        )

        # Mesma checagem usada em editar_quiz: o front usa isso para decidir
        # se mostra o formulário travado (somente leitura) ou editável, sem
        # precisar de uma segunda chamada separada.
        tentativas_estruturadas = (
            db.table("quiz_tentativa")
            .select("id")
            .eq("quiz_id", quiz_id)
            .limit(1)
            .execute()
            .data
        )
        tentativas_legado = (
            db.table("quiz_progress")
            .select("id")
            .eq("quiz_id", quiz_id)
            .limit(1)
            .execute()
            .data
        )

        return _success({
            "quiz": quiz,
            "perguntas": perguntas,
            "total_perguntas": len(perguntas),
            "possui_tentativas": bool(tentativas_estruturadas or tentativas_legado),
        })

    except Exception:
        app.logger.exception("Erro ao consultar questionário para edição.")
        return _error(
            "Não foi possível consultar o questionário.",
            500
        )


@app.route("/api/professor/salas/<sala_id>/quizzes/<quiz_id>", methods=["PATCH"])
@token_required
@professor_required
def editar_quiz(current_user, sala_id, quiz_id):

    db = get_user_supabase()
    professor_id = current_user["id"]

    if not _uuid_valido(sala_id) or not _uuid_valido(quiz_id):
        return _error("ID da sala ou do questionário inválido.", 400)

    if not _sala_do_professor(db, sala_id, professor_id):
        return _error("Sala não encontrada ou sem permissão.", 404)

    body = request.get_json(silent=True)

    if not isinstance(body, dict):
        return _error("Envie os dados em formato JSON.", 400)

    campos_permitidos = {
        "titulo",
        "descricao",
        "dificuldade",
        "xp_reward",
        "sticker_reward_id",
        "periodo_id",
        "missao_id",
        "perguntas",
        # --- NOVO: mesmos campos aceitos na criação (POST), agora editáveis ---
        "tipo",
        "peso",
        "duracao_minutos",
        "encerrar_ao_sair_guia",
        "politica_revisao",
        "janela_abre_em",
        "janela_fecha_em",
    }

    campos_desconhecidos = set(body.keys()) - campos_permitidos

    if campos_desconhecidos:
        return _error(
            f"Campos não permitidos: {', '.join(sorted(campos_desconhecidos))}.",
            400
        )

    if not body:
        return _error("Informe pelo menos um campo para atualizar.", 400)

    # 3. Localizar o questionário dentro da sala informada
    quiz_r = (
        db.table("quiz")
        .select("*")
        .eq("id", quiz_id)
        .eq("sala_id", sala_id)
        .execute()
    )

    if not quiz_r.data:
        return _error("Questionário não encontrado nesta sala.", 404)

    quiz_atual = quiz_r.data[0]

    # Bloqueia a edição se já existir QUALQUER tentativa estruturada
    # (quiz_tentativa — fluxo atual de prova/treino com cronômetro, gabarito
    # etc.) OU qualquer registro legado em quiz_progress. Checar só uma das
    # duas tabelas permitia editar perguntas por baixo de alunos que já
    # tinham tentativa em quiz_tentativa mas nenhum registro em quiz_progress.
    tentativas_estruturadas = (
        db.table("quiz_tentativa")
        .select("id")
        .eq("quiz_id", quiz_id)
        .limit(1)
        .execute()
        .data
    )

    tentativas_legado = (
        db.table("quiz_progress")
        .select("id")
        .eq("quiz_id", quiz_id)
        .limit(1)
        .execute()
        .data
    )

    if tentativas_estruturadas or tentativas_legado:
        return _error(
            "Este questionário já possui respostas registradas e não pode ser editado.",
            409
        )

    dados_atualizacao = {}

    if "titulo" in body:
        titulo = body["titulo"]

        if not isinstance(titulo, str) or not titulo.strip():
            return _error("O título do questionário é obrigatório.", 400)

        dados_atualizacao["titulo"] = titulo.strip()

    if "descricao" in body:
        descricao = body["descricao"]

        if descricao is not None and not isinstance(descricao, str):
            return _error("A descrição precisa ser um texto.", 400)

        dados_atualizacao["descricao"] = (
            descricao.strip() or None
            if descricao is not None
            else None
        )

    if "dificuldade" in body:
        dificuldade = body["dificuldade"]

        dificuldades_validas = {"facil", "medio", "dificil"}

        if not isinstance(dificuldade, str):
            return _error("Dificuldade inválida.", 400)

        dificuldade = dificuldade.strip().lower()

        if dificuldade not in dificuldades_validas:
            return _error(
                "Utilize uma dificuldade válida: facil, medio ou dificil.",
                400
            )

        dados_atualizacao["dificuldade"] = dificuldade

    if "xp_reward" in body:
        xp_raw = body["xp_reward"]

        if isinstance(xp_raw, bool):
            return _error("A recompensa de XP precisa ser um inteiro.", 400)

        try:
            xp_reward = int(xp_raw)
        except (ValueError, TypeError):
            return _error("A recompensa de XP precisa ser um inteiro.", 400)

        if isinstance(xp_raw, float) and not xp_raw.is_integer():
            return _error("A recompensa de XP não pode ter casas decimais.", 400)

        if xp_reward < 0:
            return _error("A recompensa de XP não pode ser negativa.", 400)

        dados_atualizacao["xp_reward"] = xp_reward

    if "sticker_reward_id" in body:
        sticker_id = body["sticker_reward_id"] or None

        if not _uuid_valido(sticker_id):
            return _error("ID do sticker inválido.", 400)

        if sticker_id:
            sticker_r = (
                db.table("stickers")
                .select("id")
                .eq("id", sticker_id)
                .execute()
            )

            if not sticker_r.data:
                return _error("Sticker de recompensa não encontrado.", 404)

        dados_atualizacao["sticker_reward_id"] = sticker_id

    if "periodo_id" in body:
        periodo_id = body["periodo_id"] or None

        if not _uuid_valido(periodo_id):
            return _error("ID do período inválido.", 400)

        if periodo_id and not _periodo_da_sala(
            db, periodo_id, sala_id, professor_id
        ):
            return _error("Período não encontrado nesta sala.", 404)

        dados_atualizacao["periodo_id"] = periodo_id

    if "missao_id" in body:
        missao_id = body["missao_id"] or None

        if not _uuid_valido(missao_id):
            return _error("ID da missão inválido.", 400)

        if missao_id and not _missao_da_sala(
            db, missao_id, sala_id, professor_id
        ):
            return _error("Missão não encontrada nesta sala.", 404)

        dados_atualizacao["missao_id"] = missao_id

    # --- NOVO: tipo (treino | avaliativo) -----------------------------------
    # Mudar o tipo depois de criado recalcula tentativas_permitidas junto,
    # com a mesma regra da criação (Decisão 6): treino = ilimitado (None),
    # avaliativo = 1 (nova tentativa só nasce via autorização do professor).
    if "tipo" in body:
        tipo = body["tipo"]

        if not isinstance(tipo, str) or tipo.strip().lower() not in ("treino", "avaliativo"):
            return _error("Tipo inválido. Utilize 'treino' ou 'avaliativo'.", 400)

        tipo = tipo.strip().lower()

        dados_atualizacao["tipo"] = tipo
        dados_atualizacao["tentativas_permitidas"] = None if tipo == "treino" else 1

    # --- NOVO: peso (peso individual desta prova dentro do grupo de provas) -
    if "peso" in body:
        peso_raw = body["peso"]

        try:
            peso = float(peso_raw)
        except (ValueError, TypeError):
            return _error("O peso precisa ser um número.", 400)

        if peso <= 0:
            return _error("O peso precisa ser maior que zero.", 400)

        dados_atualizacao["peso"] = peso

    # --- NOVO: duração opcional em minutos (None = sem limite) -------------
    if "duracao_minutos" in body:
        duracao_raw = body["duracao_minutos"]
        duracao_minutos = None

        if duracao_raw not in (None, ""):
            try:
                duracao_minutos = int(duracao_raw)
            except (ValueError, TypeError):
                return _error("A duração precisa ser um número inteiro de minutos.", 400)

            if duracao_minutos <= 0:
                return _error("A duração precisa ser maior que zero.", 400)

        dados_atualizacao["duracao_minutos"] = duracao_minutos

    # --- NOVO: encerrar ao sair da guia -------------------------------------
    if "encerrar_ao_sair_guia" in body:
        dados_atualizacao["encerrar_ao_sair_guia"] = bool(body["encerrar_ao_sair_guia"])

    # --- NOVO: política de revisão ------------------------------------------
    if "politica_revisao" in body:
        politica_revisao = body["politica_revisao"]

        if politica_revisao not in ("ao_finalizar", "apos_janela"):
            return _error("Política de revisão inválida.", 400)

        dados_atualizacao["politica_revisao"] = politica_revisao

    # --- NOVO: janela de aplicação opcional ---------------------------------
    # Mescla com o valor já salvo quando só um dos dois lados vem no body,
    # para checar coerência (fim > início) contra o estado real do quiz.
    if "janela_abre_em" in body or "janela_fecha_em" in body:
        janela_abre_em = (
            body["janela_abre_em"] if "janela_abre_em" in body
            else quiz_atual.get("janela_abre_em")
        ) or None
        janela_fecha_em = (
            body["janela_fecha_em"] if "janela_fecha_em" in body
            else quiz_atual.get("janela_fecha_em")
        ) or None

        if janela_abre_em and janela_fecha_em:
            inicio = _parse_dt(janela_abre_em)
            fim = _parse_dt(janela_fecha_em)

            if not inicio or not fim:
                return _error("Datas de janela inválidas.", 400)

            if fim <= inicio:
                return _error("O fim da janela precisa ser depois do início.", 400)

        if "janela_abre_em" in body:
            dados_atualizacao["janela_abre_em"] = janela_abre_em
        if "janela_fecha_em" in body:
            dados_atualizacao["janela_fecha_em"] = janela_fecha_em

    novas_perguntas = None

    if "perguntas" in body:
        novas_perguntas, erro = _normalizar_perguntas_quiz(
            body["perguntas"]
        )

        if erro:
            return _error(erro, 400)

    if not dados_atualizacao and novas_perguntas is None:
        return _error("Nenhum campo válido foi informado para atualização.", 400)

    campos_originais = {
        campo: quiz_atual.get(campo)
        for campo in (
            "titulo",
            "descricao",
            "dificuldade",
            "xp_reward",
            "sticker_reward_id",
            "periodo_id",
            "missao_id",
            "tipo",
            "peso",
            "duracao_minutos",
            "encerrar_ao_sair_guia",
            "tentativas_permitidas",
            "politica_revisao",
            "janela_abre_em",
            "janela_fecha_em",
        )
    }

    perguntas_originais = []
    perguntas_removidas = False
    metadados_atualizados = False

    try:
        if novas_perguntas is not None:
            perguntas_originais = (
                db.table("question")
                .select("*")
                .eq("quiz_id", quiz_id)
                .order("ordem")
                .execute()
                .data or []
            )

        if dados_atualizacao:
            atualizacao_r = (
                db.table("quiz")
                .update(dados_atualizacao)
                .eq("id", quiz_id)
                .eq("sala_id", sala_id)
                .execute()
            )

            if not atualizacao_r.data:
                raise RuntimeError("Não foi possível atualizar o questionário.")

            quiz_atualizado = atualizacao_r.data[0]
            metadados_atualizados = True
        else:
            quiz_atualizado = quiz_atual

        if novas_perguntas is not None:

            db.table("question").delete().eq(
                "quiz_id", quiz_id
            ).execute()

            perguntas_removidas = True

            perguntas_para_inserir = [
                {
                    **pergunta,
                    "quiz_id": quiz_id
                }
                for pergunta in novas_perguntas
            ]

            insercao_r = (
                db.table("question")
                .insert(perguntas_para_inserir)
                .execute()
            )

            if len(insercao_r.data or []) != len(perguntas_para_inserir):
                raise RuntimeError("Não foi possível salvar todas as perguntas.")

            perguntas_salvas = insercao_r.data

        else:
            perguntas_salvas = None

        return _success({
            "message": "Questionário atualizado com sucesso.",
            "quiz": quiz_atualizado,
            "perguntas": perguntas_salvas,
            "perguntas_atualizadas": novas_perguntas is not None
        })

    except Exception:
        if perguntas_removidas:
            try:
                db.table("question").delete().eq(
                    "quiz_id", quiz_id
                ).execute()

                if perguntas_originais:
                    db.table("question").insert(
                        perguntas_originais
                    ).execute()

            except Exception:
                app.logger.exception(
                    "Falha ao restaurar as perguntas anteriores do quiz."
                )

        if metadados_atualizados:
            try:
                db.table("quiz").update(
                    campos_originais
                ).eq("id", quiz_id).eq(
                    "sala_id", sala_id
                ).execute()

            except Exception:
                app.logger.exception(
                    "Falha ao restaurar os metadados anteriores do quiz."
                )

        app.logger.exception("Erro ao editar questionário.")

        return _error(
            "Não foi possível atualizar o questionário. Tente novamente.",
            500
        )

@app.route("/api/professor/salas/<sala_id>/quizzes/<quiz_id>", methods=["DELETE"])
@token_required
@professor_required
def excluir_quiz(current_user, sala_id, quiz_id):

    db = get_user_supabase()
    professor_id = current_user["id"]

    if not _uuid_valido(sala_id) or not _uuid_valido(quiz_id):
        return _error("ID da sala ou do questionário inválido.", 400)

    if not _sala_do_professor(db, sala_id, professor_id):
        return _error("Sala não encontrada ou sem permissão.", 404)

    try:
        quiz_r = (
            db.table("quiz")
            .select("id, titulo, sala_id")
            .eq("id", quiz_id)
            .eq("sala_id", sala_id)
            .execute()
        )

        if not quiz_r.data:
            return _error("Questionário não encontrado nesta sala.", 404)

        tentativas_legado = (
            db.table("quiz_progress")
            .select("id")
            .eq("quiz_id", quiz_id)
            .limit(1)
            .execute()
            .data
        )
        # NOVO: também bloquear se já existir alguma linha no novo fluxo de
        # tentativas (quiz_tentativa) — antes só checava o histórico legado
        # quiz_progress, o que deixaria excluir um quiz com tentativas já
        # registradas pelo novo fluxo.
        tentativas_novo_fluxo = (
            db.table("quiz_tentativa")
            .select("id")
            .eq("quiz_id", quiz_id)
            .limit(1)
            .execute()
            .data
        )

        if tentativas_legado or tentativas_novo_fluxo:
            return _error(
                "Este questionário possui respostas registradas e não pode ser excluído. "
                "O histórico dos alunos precisa ser preservado.",
                409
            )

        excluido = (
            db.table("quiz")
            .delete()
            .eq("id", quiz_id)
            .eq("sala_id", sala_id)
            .execute()
        )

        if not excluido.data:
            return _error("Não foi possível excluir o questionário.", 404)

        return _success({
            "message": "Questionário excluído com sucesso.",
            "quiz_id": quiz_id,
            "titulo": quiz_r.data[0]["titulo"]
        })

    except Exception:
        app.logger.exception("Erro ao excluir questionário.")

        return _error(
            "Ocorreu um erro ao excluir o questionário.",
            500
        )


@app.route("/api/professor/salas/<sala_id>/quizzes/<quiz_id>/publicar", methods=["PATCH"])
@token_required
@professor_required
def publicar_quiz(current_user, sala_id, quiz_id):
    """
    Publica (ou despublica) um quiz para a turma. Só um quiz publicado
    aparece disponível para o aluno iniciar (Decisão/seção 02: "o professor
    escolhe antes da publicação e vê claramente se aquele quiz entra na
    média"). Despublicar só é permitido se ainda não houver nenhuma
    tentativa registrada, mesma proteção já usada em excluir_quiz.
    """
    db = get_user_supabase()
    professor_id = current_user["id"]

    if not _uuid_valido(sala_id) or not _uuid_valido(quiz_id):
        return _error("ID da sala ou do questionário inválido.", 400)

    if not _sala_do_professor(db, sala_id, professor_id):
        return _error("Sala não encontrada ou sem permissão.", 404)

    body = request.get_json(silent=True) or {}
    publicar = body.get("publicar", True)
    if not isinstance(publicar, bool):
        return _error("O campo 'publicar' precisa ser verdadeiro ou falso.", 400)

    quiz_r = (
        db.table("quiz")
        .select("*")
        .eq("id", quiz_id)
        .eq("sala_id", sala_id)
        .execute()
    )
    if not quiz_r.data:
        return _error("Questionário não encontrado nesta sala.", 404)

    perguntas = (
        db.table("question").select("id").eq("quiz_id", quiz_id).execute().data or []
    )
    if publicar and not perguntas:
        return _error("Não é possível publicar um questionário sem perguntas.", 400)

    if not publicar:
        tentativas = (
            db.table("quiz_tentativa")
            .select("id")
            .eq("quiz_id", quiz_id)
            .limit(1)
            .execute()
            .data
        )
        if tentativas:
            return _error(
                "Este questionário já possui tentativas registradas e não pode ser despublicado.",
                409,
            )

    try:
        agora = datetime.now(timezone.utc).isoformat() if publicar else None
        upd = (
            db.table("quiz")
            .update({"publicado_em": agora})
            .eq("id", quiz_id)
            .eq("sala_id", sala_id)
            .execute()
        )
        if not upd.data:
            return _error("Não foi possível atualizar a publicação.", 500)

        return _success({
            "message": "Questionário publicado." if publicar else "Questionário despublicado.",
            "quiz": upd.data[0],
        })

    except Exception:
        app.logger.exception("Erro ao publicar/despublicar questionário.")
        return _error("Não foi possível atualizar a publicação. Tente novamente.", 500)


@app.route("/api/professor/salas/<sala_id>/desempenho-consolidado", methods=["GET"])
@token_required
@professor_required
def desempenho_consolidado(current_user, sala_id):
    db = get_user_supabase()
    if not _sala_do_professor(db, sala_id, current_user["id"]):
        return _error("Sala não encontrada ou sem permissão.", 404)

    periodo_id = request.args.get("periodo_id")
    periodos = db.table("periodos").select("id, nome").eq("sala_id", sala_id).order("criado_em").execute().data

    try:
        q = db.table("vw_desempenho_consolidado").select("*").eq("sala_id", sala_id)
        if periodo_id:
            missoes_periodo = (
                db.table("missoes").select("id").eq("sala_id", sala_id).eq("periodo_id", periodo_id).execute().data
            )
            ids_missoes = [m["id"] for m in missoes_periodo]
            if not ids_missoes:
                return _success({"registros": [], "periodos": periodos})
            q = q.in_("missao_id", ids_missoes)
        registros = q.order("aluno_nome").execute().data
        return _success({"registros": registros, "periodos": periodos})
    except Exception as e:
        return _error(str(e), 500)


# =============================================================================
# PROFESSOR — BIBLIOTECA DE MATERIAIS (COM SUPORTE A ARQUIVAR)
# =============================================================================
_BIBLIO_EXTENSOES_PERMITIDAS = {"pdf", "png", "jpg", "jpeg", "webp"}


def _ler_corpo_material():
    if request.content_type and "multipart/form-data" in request.content_type:
        body = request.form
        anexo = request.files.get("anexo")
        links_raw = body.get("links")
        try:
            links = json.loads(links_raw) if links_raw else []
        except (TypeError, ValueError):
            links = []
        return body, anexo, links
    body = request.get_json(silent=True) or {}
    return body, None, (body.get("links") or [])


def _upload_anexo_biblioteca(db, arquivo):
    if not arquivo or not arquivo.filename:
        return None, None, "Nenhum arquivo selecionado."
    extensao = arquivo.filename.rsplit(".", 1)[-1].lower() if "." in arquivo.filename else ""
    if extensao not in _BIBLIO_EXTENSOES_PERMITIDAS:
        permitidas = ", ".join(sorted(_BIBLIO_EXTENSOES_PERMITIDAS))
        return None, None, f"Tipo de arquivo não permitido para a biblioteca. Use um dos formatos: {permitidas}."
    url, erro = _upload_anexo_geral(db, arquivo, "biblioteca/")
    if erro:
        return None, None, erro
    return url, arquivo.filename, None


@app.route("/api/professor/salas/<sala_id>/biblioteca", methods=["GET"])
@token_required
@professor_required
def biblioteca_professor(current_user, sala_id):
    db = get_user_supabase()
    if not _sala_do_professor(db, sala_id, current_user["id"]):
        return _error("Sala não encontrada ou sem permissão.", 404)

    missoes = db.table("missoes").select("id, titulo, ordem").eq("sala_id", sala_id).order("ordem").execute().data

    q = (
        db.table("biblioteca_materiais")
        .select("*, missoes(titulo)")
        .eq("sala_id", sala_id)
        .order("criado_em", desc=True)
    )
    
    missao_filtro = request.args.get("missao_id", "")
    if missao_filtro:
        q = q.eq("missao_id", missao_filtro)
        
    status_filtro = request.args.get("status", "")
    if status_filtro:
        q = q.eq("status", status_filtro)
    else:
        q = q.neq("status", "arquivado")

    materiais = q.execute().data

    return _success({
        "missoes": missoes,
        "materiais": materiais,
        "pendentes_aprovacao": sum(1 for m in materiais if m.get("status") == "pendente"),
    })


@app.route("/api/professor/salas/<sala_id>/biblioteca", methods=["POST"])
@token_required
@professor_required
def criar_material(current_user, sala_id):
    db = get_user_supabase()
    if not _sala_do_professor(db, sala_id, current_user["id"]):
        return _error("Sala não encontrada ou sem permissão.", 404)

    body, anexo, links = _ler_corpo_material()
    titulo = body.get("titulo", "").strip()
    if not titulo:
        return _error("O título do material é obrigatório.")

    missao_id = body.get("missao_id") or None
    if missao_id and not _missao_da_sala(db, missao_id, sala_id, current_user["id"]):
        return _error("Missão inválida para esta sala.", 404)

    anexo_url, anexo_nome = None, None
    if anexo and anexo.filename:
        anexo_url, anexo_nome, erro_anexo = _upload_anexo_biblioteca(db, anexo)
        if erro_anexo:
            return _error(erro_anexo, 400)

    try:
        r = db.table("biblioteca_materiais").insert({
            "professor_id": current_user["id"],
            "sala_id": sala_id,
            "missao_id": missao_id,
            "titulo": titulo,
            "descricao": body.get("descricao") or None,
            "links": links,
            "anexo_url": anexo_url,
            "anexo_nome": anexo_nome,
            "status": "aprovado",
            "criado_por": current_user["id"],
            "criado_por_role": "professor",
        }).execute()
        return _success(r.data[0], 201)
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/professor/salas/<sala_id>/biblioteca/<material_id>", methods=["PUT"])
@token_required
@professor_required
def editar_material(current_user, sala_id, material_id):
    db = get_user_supabase()
    material_atual = _material_da_sala(db, material_id, sala_id, current_user["id"])
    if not material_atual:
        return _error("Material não encontrado ou sem permissão.", 404)

    body, anexo, links = _ler_corpo_material()
    titulo = body.get("titulo", "").strip()
    if not titulo:
        return _error("O título do material é obrigatório.")

    missao_id = body.get("missao_id") or None
    if missao_id and not _missao_da_sala(db, missao_id, sala_id, current_user["id"]):
        return _error("Missão inválida para esta sala.", 404)

    # Adicionado "arquivado" nas opções válidas de status
    status_novo = (body.get("status") or material_atual.get("status") or "aprovado").strip().lower()
    if status_novo not in ("pendente", "aprovado", "arquivado"):
        return _error("Status inválido. Use 'pendente', 'aprovado' ou 'arquivado'.", 400)

    dados = {
        "titulo": titulo,
        "descricao": body.get("descricao") or None,
        "missao_id": missao_id,
        "links": links,
        "status": status_novo,
    }
    if status_novo == "aprovado" and material_atual.get("status") != "aprovado":
        dados["aprovado_por"] = current_user["id"]
        dados["aprovado_em"] = datetime.now(timezone.utc).isoformat()

    if anexo and anexo.filename:
        anexo_url, anexo_nome, erro_anexo = _upload_anexo_biblioteca(db, anexo)
        if erro_anexo:
            return _error(erro_anexo, 400)
        dados["anexo_url"] = anexo_url
        dados["anexo_nome"] = anexo_nome

    try:
        r = db.table("biblioteca_materiais").update(dados).eq("id", material_id).execute()
        return _success(r.data[0] if r.data else None)
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/professor/salas/<sala_id>/biblioteca/<material_id>", methods=["DELETE"])
@token_required
@professor_required
def excluir_material(current_user, sala_id, material_id):
    db = get_user_supabase()
    if not _material_da_sala(db, material_id, sala_id, current_user["id"]):
        return _error("Material não encontrado ou sem permissão.", 404)
    try:
        db.table("biblioteca_materiais").delete().eq("id", material_id).execute()
        return _success({"message": "Material removido."})
    except Exception as e:
        return _error(str(e), 500)

# =============================================================================
# PROFESSOR — GERAÇÃO DE QUIZ COM GEMINI (não acessa dados de sala/aluno)
# =============================================================================
_GEMINI_MAX_TENTATIVAS = 3          # nº de tentativas antes de desistir
_GEMINI_TIMEOUT_SEGUNDOS = 20        # timeout por chamada (cobre "demora")
_GEMINI_BACKOFF_BASE_SEGUNDOS = 1.5  # espera entre tentativas (1.5s, 3s, ...)


def _gemini_erro_e_transitorio(exc: Exception) -> bool:
    """
    True se o erro for transitório (vale a pena tentar de novo): 503
    (serviço sobrecarregado/indisponível), outros 5xx, ou timeout de rede.
    False para erros que não vão se resolver tentando de novo (ex: 400 de
    prompt inválido, 401/403 de API key errada) — nesses, falha na hora.
    """
    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.APIError):
        codigo = getattr(exc, "code", None)
        return bool(codigo) and 500 <= int(codigo) < 600
    # Timeouts de rede (httpx/requests) não chegam como APIError
    texto = str(exc).lower()
    return "timeout" in texto or "timed out" in texto


@app.route("/api/professor/gemini/gerar-quiz", methods=["POST"])
@token_required
@professor_required
def gerar_quiz_gemini(current_user):
    if genai_client is None:
        return _error("Serviço de geração de quiz indisponível (GEMINI_API_KEY não configurada).", 500)

    body = request.get_json(silent=True) or {}
    tema = (body.get("tema") or "").strip()

    quantidade_raw = body.get("quantidade", 5)
    try:
        quantidade = int(quantidade_raw)
    except (ValueError, TypeError):
        return _error("A quantidade de perguntas precisa ser um número inteiro.", 400)
    if quantidade < 1 or quantidade > 20:
        return _error("A quantidade de perguntas deve estar entre 1 e 20.", 400)

    dificuldade = body.get("dificuldade", "medio")
    if not isinstance(dificuldade, str) or dificuldade.strip().lower() not in ("facil", "medio", "dificil"):
        return _error("Dificuldade inválida. Utilize facil, medio ou dificil.", 400)
    dificuldade = dificuldade.strip().lower()

    if not tema:
        return _error("Informe o tema do quiz.", 400)

    prompt = (
        f"Gere {quantidade} perguntas de múltipla escolha sobre '{tema}', "
        f"nível de dificuldade '{dificuldade}'. Responda SOMENTE em JSON, "
        "no formato: "
        '{"perguntas": [{"pergunta": "...", "opcoes": ["A", "B", "C", "D"], "resposta_correta": "A"}]}'
    )

    ultimo_erro = None

    for tentativa in range(1, _GEMINI_MAX_TENTATIVAS + 1):
        try:
            response = genai_client.models.generate_content(
                model="gemini-3.7-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    http_options=types.HttpOptions(
                        timeout=_GEMINI_TIMEOUT_SEGUNDOS * 1000  # em ms
                    ),
                ),
            )

            try:
                dados = json.loads(response.text)
            except (TypeError, ValueError, json.JSONDecodeError):
                app.logger.exception(
                    "IA respondeu em formato inesperado ao gerar quiz (tentativa %s).",
                    tentativa,
                )
                return _error(
                    "A IA retornou uma resposta em formato inesperado. Tente novamente.",
                    502,
                )

            return _success(dados)

        except Exception as e:
            ultimo_erro = e

            if not _gemini_erro_e_transitorio(e):
                app.logger.exception("Erro não recuperável ao gerar quiz com a IA.")
                return _error(
                    "Não foi possível gerar o quiz com a IA. Verifique o tema informado "
                    "e tente novamente.",
                    502,
                )

            app.logger.warning(
                "Falha transitória da IA ao gerar quiz (tentativa %s/%s): %s",
                tentativa, _GEMINI_MAX_TENTATIVAS, e,
            )

            if tentativa < _GEMINI_MAX_TENTATIVAS:
                time.sleep(_GEMINI_BACKOFF_BASE_SEGUNDOS * tentativa)

    # Esgotou as tentativas — erro transitório persistente (ex: 503 contínuo)
    app.logger.error("IA indisponível após %s tentativas: %s", _GEMINI_MAX_TENTATIVAS, ultimo_erro)
    return _error(
        "O serviço de geração por IA está indisponível no momento. "
        "Tente novamente em alguns minutos ou monte o quiz manualmente.",
        503,
    )


# =============================================================================
# ALUNO — DASHBOARD / TRILHA
# =============================================================================
@app.route("/api/aluno/dashboard", methods=["GET"])
@token_required
def dashboard_aluno(current_user):
    db = get_user_supabase()
    aluno_id = current_user["id"]
    sala_id = _get_vinculo_aluno(db, aluno_id)

    if not sala_id:
        return _success({"tem_sala": False})

    sala_r = (
            db.table("salas")
            .select("id, nome, codigo_acesso, jogos_bloqueados, perfis!salas_professor_id_fkey(nome)")
            .eq("id", sala_id)
            .execute()
        )
    sala = sala_r.data[0] if sala_r.data else None

    periodos_sala = db.table("periodos").select("id, nome").eq("sala_id", sala_id).order("criado_em").execute().data
    equipes_sala = db.table("equipes").select("id, nome, periodo_id").eq("sala_id", sala_id).execute().data
    equipe_ids_sala = [e["id"] for e in equipes_sala]
    equipes_map = {e["id"]: e for e in equipes_sala}

    equipe = None
    equipe_periodo_nome = None
    colegas = []

    if equipe_ids_sala:
        membro_r = (
            db.table("equipe_membros")
            .select("equipe_id")
            .eq("aluno_id", aluno_id)
            .in_("equipe_id", equipe_ids_sala)
            .execute().data
        )
        if membro_r:
            periodo_order = {p["id"]: i for i, p in enumerate(periodos_sala)}
            equipes_aluno = [equipes_map[m["equipe_id"]] for m in membro_r if m["equipe_id"] in equipes_map]
            equipes_aluno.sort(key=lambda e: periodo_order.get(e.get("periodo_id"), -1), reverse=True)
            equipe_atual = equipes_aluno[0] if equipes_aluno else None

            if equipe_atual:
                equipe = equipe_atual
                periodo_ativo_id = equipe_atual.get("periodo_id")
                periodo_nomes = {p["id"]: p["nome"] for p in periodos_sala}
                equipe_periodo_nome = periodo_nomes.get(periodo_ativo_id, "")

                membros_r = db.table("equipe_membros").select("perfis(id, nome)").eq("equipe_id", equipe["id"]).execute().data
                colegas = [
                    {"id": m["perfis"]["id"], "nome": m["perfis"]["nome"]}
                    for m in membros_r
                    if m.get("perfis") and m["perfis"]["id"] != aluno_id
                ]

    periodos_trilha, total, concluidas = _build_periodos_trilha(db, aluno_id, sala_id)

    all_quizzes = (
        db.table("quiz")
        .select("id, titulo, dificuldade, xp_reward")
        .eq("sala_id", sala_id)
        .order("criado_em", desc=True)
        .execute().data
    )
    quiz_ids_all = [q["id"] for q in all_quizzes]
    respondidos_ids = set()
    if quiz_ids_all:
        resp_r = (
            db.table("quiz_progress")
            .select("quiz_id")
            .eq("aluno_id", aluno_id)
            .in_("quiz_id", quiz_ids_all)
            .execute().data
        )
        respondidos_ids = {r["quiz_id"] for r in resp_r}
    quizzes_disponiveis = [q for q in all_quizzes if q["id"] not in respondidos_ids]

    return _success({
        "tem_sala": True,
        "sala": sala,
        "equipe": equipe,
        "equipe_periodo_nome": equipe_periodo_nome,
        "colegas": colegas,
        "periodos_trilha": periodos_trilha,
        "total": total,
        "concluidas": concluidas,
        "quizzes_disponiveis": quizzes_disponiveis,
    })

def _biblioteca_da_sala(db, sala_id, missao_id_filtro=None, aluno_id=None):
    """
    Materiais da biblioteca de uma sala, do ponto de vista do ALUNO: só
    materiais 'aprovado' (visíveis a toda a turma) + as PRÓPRIAS propostas
    'pendente' do aluno (para ele acompanhar o status da sua sugestão,
    mesmo antes de aprovada). O RLS (policy "biblio_select") já impõe essa
    mesma regra como camada 2, então mesmo que este filtro tivesse um erro
    aqui, o banco não devolveria material pendente de outro aluno.
    """
    q = (
        db.table("biblioteca_materiais")
        .select("*, missoes(id, titulo, ordem)")
        .eq("sala_id", sala_id)
        .order("criado_em", desc=True)
    )
    if missao_id_filtro:
        q = q.eq("missao_id", missao_id_filtro)
    materiais = q.execute().data
    return [
        m for m in materiais
        if m.get("status") == "aprovado" or (aluno_id and m.get("criado_por") == aluno_id)
    ]


@app.route("/api/aluno/biblioteca", methods=["GET"])
@token_required
def biblioteca_aluno(current_user):
    db = get_user_supabase()
    sala_id = _get_vinculo_aluno(db, current_user["id"])

    if not sala_id:
        return _success({"materiais": []})

    materiais = _biblioteca_da_sala(db, sala_id, request.args.get("missao_id", ""), current_user["id"])
    return _success({"materiais": materiais})


@app.route("/api/aluno/biblioteca", methods=["POST"])
@token_required
def propor_material_aluno(current_user):
    """
    Aluno propõe um material para a biblioteca: entra como status='pendente'
    e só fica visível para a turma depois que o professor aprovar (PUT
    .../biblioteca/<id> com status='aprovado'). O próprio aluno continua
    vendo a própria proposta enquanto pendente (ver _biblioteca_da_sala).

    Aceita multipart/form-data (com anexo PDF/imagem) ou JSON (só links/texto).
    """
    db = get_user_supabase()
    aluno_id = current_user["id"]
    sala_id = _get_vinculo_aluno(db, aluno_id)
    if not sala_id:
        return _error("Você não está matriculado em nenhuma sala.", 403)

    body, anexo, links = _ler_corpo_material()
    titulo = body.get("titulo", "").strip()
    if not titulo:
        return _error("O título do material é obrigatório.")

    missao_id = body.get("missao_id") or None
    if missao_id:
        missao_r = db.table("missoes").select("id").eq("id", missao_id).eq("sala_id", sala_id).execute()
        if not missao_r.data:
            return _error("Missão inválida para esta sala.", 404)

    anexo_url, anexo_nome = None, None
    if anexo and anexo.filename:
        anexo_url, anexo_nome, erro_anexo = _upload_anexo_biblioteca(db, anexo)
        if erro_anexo:
            return _error(erro_anexo, 400)

    sala_r = db.table("salas").select("professor_id").eq("id", sala_id).execute()
    if not sala_r.data:
        return _error("Sala não encontrada.", 404)
    professor_id = sala_r.data[0]["professor_id"]

    try:
        r = db.table("biblioteca_materiais").insert({
            "professor_id": professor_id,
            "sala_id": sala_id,
            "missao_id": missao_id,
            "titulo": titulo,
            "descricao": body.get("descricao") or None,
            "links": links,
            "anexo_url": anexo_url,
            "anexo_nome": anexo_nome,
            "status": "pendente",
            "criado_por": aluno_id,
            "criado_por_role": "aluno",
        }).execute()

        _criar_notificacao(
            db, professor_id,
            "Novo material pendente de aprovação",
            f"{current_user['nome']} propôs o material \"{titulo}\" para a biblioteca.",
            link=f"/professor/biblioteca?material_id={r.data[0]['id']}",
        )
        return _success({
            "material": r.data[0],
            "message": "Material enviado para aprovação do professor.",
        }, 201)
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/aluno/salas/<sala_id>/biblioteca", methods=["GET"])
@token_required
def biblioteca_aluno_por_sala(current_user, sala_id):
    """
    Alias de `/api/aluno/biblioteca` que aceita `sala_id` na URL — existe só
    por compatibilidade com o app mobile, que chama esse padrão (o mesmo da
    rota do professor). O `sala_id` do path é tratado como não-confiável:
    a fonte de verdade continua sendo o vínculo real do aluno
    (`_get_vinculo_aluno`); se não bater, 403. Isso evita que o aluno consiga
    "espiar" a biblioteca de outra sala só editando a URL — mesmo que o RLS
    já bloqueasse a leitura, é a mesma camada 2 de checagem explícita usada
    no restante do arquivo (ver `_sala_do_professor` e afins).

    Prefira migrar o app para `/api/aluno/biblioteca` (sem sala_id) quando
    possível: o aluno só pertence a 1 sala, então o path param é redundante
    e essa rota pode ser removida no futuro.
    """
    db = get_user_supabase()
    sala_vinculada = _get_vinculo_aluno(db, current_user["id"])
    if not sala_vinculada or sala_vinculada != sala_id:
        return _error("Sala não encontrada ou sem permissão.", 403)

    materiais = _biblioteca_da_sala(db, sala_id, request.args.get("missao_id", ""), current_user["id"])
    return _success({"materiais": materiais})

@app.route("/api/aluno/missoes/<missao_id>", methods=["GET"])
@token_required
def ver_missao_aluno(current_user, missao_id):
    """
    Consulta de uma missão pelo aluno. Usa `_missao_desbloqueada` — a MESMA
    regra de desbloqueio usada na trilha (_build_periodos_trilha) e no envio
    (enviar_missao) — para que as três rotas nunca mais divirjam sobre se
    esta missão está ou não liberada para o aluno.

    Se a missão está em rascunho, devolve o formato "bloqueado" (sem
    conteúdo) do mesmo jeito que a trilha — mesma regra, mesmo resultado,
    não importa por qual rota o aluno chegou até ela.
    """
    db = get_user_supabase()
    aluno_id = current_user["id"]

    missao_r = (
        db.table("missoes")
        .select("*, stickers(imagem_url, nome, raridade), salas(id, nome)")
        .eq("id", missao_id)
        .execute()
    )
    missao = missao_r.data[0] if missao_r.data else None
    if not missao:
        return _error("Missão não encontrada.", 404)

    sala_id = missao["salas"]["id"]
    if _get_vinculo_aluno(db, aluno_id) != sala_id:
        return _error("Acesso negado.", 403)

    if missao.get("status") == "rascunho":
        missao_out = _serializar_missao_para_aluno(missao, desbloqueada=False)
        return _success({
            "missao": missao_out,
            "progresso": None,
            "bloqueada": True,
            "sala_id": sala_id,
            "materiais": [],
            "equipe": None,
        })

    desbloqueada = _missao_desbloqueada(db, aluno_id, missao_id)

    prog_r = (
        db.table("progresso_missoes")
        .select("*")
        .eq("aluno_id", aluno_id)
        .eq("missao_id", missao_id)
        .execute()
    )
    progresso = prog_r.data[0] if prog_r.data else None

    equipe = None
    if missao.get("modalidade") == "equipe":
        equipe = _equipe_do_aluno_no_periodo(db, aluno_id, sala_id, missao.get("periodo_id"))

    materiais = (
        db.table("biblioteca_materiais")
        .select("id, titulo, descricao, links, anexo_url, anexo_nome")
        .eq("missao_id", missao_id)
        .eq("status", "aprovado")
        .order("criado_em")
        .execute().data
    )

    anexos_entrega = []
    if progresso:
        anexos_entrega = (
            db.table("progresso_missoes_anexos")
            .select("id, url, nome_arquivo, criado_em")
            .eq("progresso_id", progresso["id"])
            .order("criado_em")
            .execute().data
        )

    return _success({
        "missao": {**missao, "desbloqueada": desbloqueada},
        "progresso": progresso,
        "anexos_entrega": anexos_entrega,
        "bloqueada": not desbloqueada,
        "sala_id": sala_id,
        "materiais": materiais,
        "equipe": equipe,
    })


_MAX_ANEXOS_ENTREGA = 3


@app.route("/api/aluno/missoes/enviar", methods=["POST"])
@token_required
def enviar_missao(current_user):
    """
    Envia (ou reenvia) a entrega de uma missão: texto + até 3 anexos.

    Aceita multipart/form-data: `missao_id`, `texto` (opcional) e até 3
    arquivos em `request.files.getlist("anexos")`. Também aceita JSON puro
    (sem anexo, só texto), para compatibilidade com entregas que não
    exigem arquivo.

    Unificação do desbloqueio: usa `_missao_desbloqueada` — a MESMA regra
    de ver_missao_aluno e _build_periodos_trilha — então uma missão que
    aparece bloqueada na trilha ou na consulta NUNCA pode ser enviada por
    aqui (antes desta correção, enviar_missao não checava desbloqueio
    nenhum).

    Modalidade 'equipe': a entrega é gravada para TODOS os membros da
    equipe do aluno nesse período (uma linha de progresso por membro, cada
    uma com o mesmo equipe_id/texto/anexos) — assim a trigger de XP e o RLS
    por aluno continuam funcionando sem caso especial, e cada membro vê a
    entrega no próprio progresso.
    """
    db = get_user_supabase()
    aluno_id = current_user["id"]

    if request.content_type and "multipart/form-data" in request.content_type:
        body = request.form
        anexos = [f for f in request.files.getlist("anexos") if f and f.filename][:_MAX_ANEXOS_ENTREGA + 1]
    else:
        body = request.get_json(silent=True) or {}
        anexos = []

    missao_id = body.get("missao_id")
    if not missao_id:
        return _error("Informe a missão.")

    texto_entrega = (body.get("texto") or "").strip() or None

    if len(anexos) > _MAX_ANEXOS_ENTREGA:
        return _error(f"No máximo {_MAX_ANEXOS_ENTREGA} arquivos por entrega.", 400)

    if not texto_entrega and not anexos:
        return _error("Envie um texto ou pelo menos um arquivo para a entrega.", 400)

    try:
        missao_r = (
            db.table("missoes")
            .select("id, sala_id, periodo_id, data_limite, status, modalidade, titulo")
            .eq("id", missao_id)
            .execute()
        )
        if not missao_r.data:
            return _error("Missão não encontrada.", 404)
        missao = missao_r.data[0]

        if _get_vinculo_aluno(db, aluno_id) != missao["sala_id"]:
            return _error("Acesso negado.", 403)

        if missao.get("status") != "publicada":
            return _error("Esta missão ainda não está disponível.", 403)

        if not _missao_desbloqueada(db, aluno_id, missao_id):
            return _error("Complete as missões anteriores (e aguarde a correção do professor) antes de enviar esta.", 403)

        # Modalidade 'equipe': aluno precisa ter equipe no período da missão.
        alunos_destino = [aluno_id]
        equipe_id = None
        if missao.get("modalidade") == "equipe":
            equipe = _equipe_do_aluno_no_periodo(db, aluno_id, missao["sala_id"], missao.get("periodo_id"))
            if not equipe:
                return _error("Você precisa estar em uma equipe para enviar esta missão.", 403)
            equipe_id = equipe["id"]
            alunos_destino = [m["id"] for m in equipe["membros"]] or [aluno_id]

        existentes = (
            db.table("progresso_missoes")
            .select("id, aluno_id, status")
            .eq("missao_id", missao_id)
            .in_("aluno_id", alunos_destino)
            .execute()
        ).data or []
        if any(e["status"] == "corrigido" for e in existentes):
            return _error("Esta missão já foi corrigida e não pode ser reenviada.", 409)
        existentes_por_aluno = {e["aluno_id"]: e for e in existentes}

        anexos_enviados = []  
        for arquivo in anexos:
            url, erro_anexo = _upload_anexo_geral(db, arquivo, "entregas/")
            if erro_anexo:
                return _error(erro_anexo, 400)
            anexos_enviados.append({"url": url, "nome_arquivo": arquivo.filename})

        atrasado = False
        dl = _parse_dt(missao.get("data_limite"))
        if dl and datetime.now(timezone.utc) > dl:
            atrasado = True

        agora = datetime.now(timezone.utc).isoformat()
        dados_entrega = {
            "status": "entregue",
            "entregue_em": agora,
            "texto_entrega": texto_entrega,
            "equipe_id": equipe_id,
        }
        if anexos_enviados:
            dados_entrega["url_entrega"] = anexos_enviados[0]["url"]

        progresso_ids_por_aluno = {}
        for destino_id in alunos_destino:
            # Para o próprio aluno que está enviando, o client RLS normal
            # (db) já autoriza a operação. Para os colegas de equipe, o
            # RLS de progresso_missoes exige aluno_id = auth.uid(), então
            # usamos o client admin (service role) para propagar a entrega
            # — é uma decisão do backend, não algo que o RLS do aluno
            # deveria precisar permitir.
            cliente_insercao = db if destino_id == aluno_id else supabase_admin
            if cliente_insercao is None:
                return _error(
                    "Configuração do servidor incompleta (SUPABASE_SERVICE_KEY "
                    "ausente) — não é possível registrar a entrega para toda a equipe.",
                    500,
                )

            existente = existentes_por_aluno.get(destino_id)
            if existente:
                cliente_insercao.table("progresso_missoes").update(dados_entrega).eq("id", existente["id"]).execute()
                progresso_ids_por_aluno[destino_id] = existente["id"]
            else:
                r = cliente_insercao.table("progresso_missoes").insert({
                    "aluno_id": destino_id,
                    "missao_id": missao_id,
                    **dados_entrega,
                }).execute()
                progresso_ids_por_aluno[destino_id] = r.data[0]["id"]
  
        if anexos_enviados:
            for destino_id, progresso_id in progresso_ids_por_aluno.items():
                cliente_insercao = db if destino_id == aluno_id else supabase_admin
                cliente_insercao.table("progresso_missoes_anexos").delete().eq("progresso_id", progresso_id).execute()
                cliente_insercao.table("progresso_missoes_anexos").insert([
                    {"progresso_id": progresso_id, "url": a["url"], "nome_arquivo": a["nome_arquivo"]}
                    for a in anexos_enviados
                ]).execute()

        # Notifica o professor da sala de que a missão foi entregue (não é dúvida).
        sala_r = db.table("salas").select("professor_id").eq("id", missao["sala_id"]).execute()
        if sala_r.data:
            professor_id = sala_r.data[0]["professor_id"]
            if equipe_id:
                mensagem = f"A equipe de {current_user['nome']} entregou a missão \"{missao['titulo']}\"."
            else:
                mensagem = f"{current_user['nome']} entregou a missão \"{missao['titulo']}\"."
            _criar_notificacao(
                db, professor_id,
                "Nova entrega de missão",
                mensagem,
                link=f"/professor/salas/{missao['sala_id']}/entregas"
            )

        return _success({
            "message": "Missão enviada! Aguarde a correção do professor. 🚀",
            "atrasado": atrasado,
            "enviado_para_equipe": equipe_id is not None,
        })
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/aluno/entrar-sala", methods=["POST"])
@token_required
def entrar_sala_por_codigo(current_user):
    db = get_user_supabase()

    aluno_id = current_user["id"]

    body = request.get_json() or {}

    codigo = body.get("codigo_acesso", "").strip().upper()

    if not codigo:
        return _error("Informe o código da sala.")

    try:
        # Procura a sala pelo código
        sala_r = (
            db.table("salas")
            .select("id, nome, codigo_acesso")
            .eq("codigo_acesso", codigo)
            .execute()
        )

        if not sala_r.data:
            return _error(
                "Código de sala inválido.",
                404
            )

        sala = sala_r.data[0]

        # Verifica se o aluno já está nessa sala
        existente = (
            db.table("aluno_salas")
            .select("sala_id")
            .eq("sala_id", sala["id"])
            .eq("aluno_id", aluno_id)
            .execute()
        )

        if existente.data:
            return _success({
                "message": "Você já está nesta sala.",
                "sala": sala
            })

        # Adiciona o aluno à sala
        db.table("aluno_salas").insert({
            "aluno_id": aluno_id,
            "sala_id": sala["id"]
        }).execute()

        return _success({
            "message": "Você entrou na sala com sucesso!",
            "sala": sala
        }, 201)

    except Exception as e:
        return _error(str(e), 500)

def entrar_sala_por_codigo(current_user):
    db = get_user_supabase()
    aluno_id = current_user["id"]
    body = request.get_json() or {}
    codigo = body.get("codigo_sala", "").strip().upper()
    if not codigo:
        return _error("Informe o código da sala.")

    try:
        sala_r = db.table("salas").select("id, nome").eq("codigo_acesso", codigo).execute()
        if not sala_r.data:
            return _error("Código inválido. Verifique com seu professor.", 404)
        sala = sala_r.data[0]

        ja_tem = db.table("aluno_salas").select("sala_id").eq("aluno_id", aluno_id).execute()
        if ja_tem.data:
            return _error("Você já está matriculado em uma sala.", 409)

        db.table("aluno_salas").insert({"aluno_id": aluno_id, "sala_id": sala["id"]}).execute()
        return _success({"message": f"Você entrou na sala '{sala['nome']}'!", "sala": sala}, 201)
    except Exception as e:
        return _error(str(e), 500)
    
@app.route("/api/aluno/quiz/<quiz_id>", methods=["GET"])
@token_required
def ver_quiz_aluno(current_user, quiz_id):
    """
    Permite ao aluno visualizar os detalhes de um quiz específico 
    e suas respectivas perguntas para resolução (omitindo o gabarito).
    """
    db = get_user_supabase()
    aluno_id = current_user["id"]

    if not _uuid_valido(quiz_id):
        return _error("ID do questionário inválido.", 400)

    sala_id = _get_vinculo_aluno(db, aluno_id)
    if not sala_id:
        return _error("Você não está matriculado em nenhuma sala.", 403)

    quiz_r = (
        db.table("quiz")
        .select("*")
        .eq("id", quiz_id)
        .eq("sala_id", sala_id)
        .execute()
    )
    if not quiz_r.data:
        return _error("Quiz não encontrado ou sem acesso.", 404)
    
    quiz = quiz_r.data[0]

    progresso_r = (
        db.table("quiz_progress")
        .select("*")
        .eq("aluno_id", aluno_id)
        .eq("quiz_id", quiz_id)
        .execute()
    )
    ja_respondido = bool(progresso_r.data)
    progresso = progresso_r.data[0] if ja_respondido else None

    perguntas_r = (
        db.table("question")
        .select("id, question, option_a, option_b, option_c, option_d, ordem")
        .eq("quiz_id", quiz_id)
        .order("ordem")
        .execute()
    )
    perguntas = perguntas_r.data or []

    return _success({
        "quiz": quiz,
        "perguntas": perguntas,
        "ja_respondido": ja_respondido,
        "progresso": progresso
    })


@app.route("/api/aluno/quiz/<quiz_id>/responder", methods=["POST"])
@token_required
def responder_quiz(current_user, quiz_id):
    db = get_user_supabase()
    aluno_id = current_user["id"]
    sala_id = _get_vinculo_aluno(db, aluno_id)
    if not sala_id:
        return _error("Você não está matriculado em nenhuma sala.", 403)

    quiz_r = db.table("quiz").select("*").eq("id", quiz_id).execute()
    quiz = quiz_r.data[0] if quiz_r.data else None
    if not quiz or quiz["sala_id"] != sala_id:
        return _error("Quiz não encontrado ou sem acesso.", 404)

    ja_existe = (
        db.table("quiz_progress")
        .select("id")
        .eq("aluno_id", aluno_id)
        .eq("quiz_id", quiz_id)
        .execute()
    )
    if ja_existe.data:
        return _error("Você já respondeu este quiz.", 409)

    body = request.get_json() or {}
    respostas = body.get("respostas", {})

    perguntas = (
        db.table("question")
        .select("*")
        .eq("quiz_id", quiz_id)
        .order("ordem")
        .execute().data
    )
    if not perguntas:
        return _error("Este quiz não possui perguntas.")

    correct_answers = sum(
        1 for p in perguntas
        if str(respostas.get(p["id"], "")).strip().lower() == str(p.get("correct_answer", "")).strip().lower()
    )
    total_questions = len(perguntas)
    score = round((correct_answers / total_questions) * 100, 2) if total_questions > 0 else 0.0

    try:
        db.table("quiz_progress").insert({
            "aluno_id": aluno_id,
            "quiz_id": quiz_id,
            "score": score,
            "correct_answers": correct_answers,
            "total_questions": total_questions,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "is_late": False,
        }).execute()
        return _success({
            "message": f"Quiz concluído! Você acertou {correct_answers}/{total_questions} ({score:.1f}%).",
            "score": score,
            "correct_answers": correct_answers,
            "total_questions": total_questions,
        })
    except Exception as e:
        return _error(str(e), 500)


# =============================================================================
# NOTIFICAÇÕES
# =============================================================================
@app.route("/api/notificacoes", methods=["GET"])
@token_required
def listar_notificacoes(current_user):
    db = get_user_supabase()
    try:
        notificacoes = (
            db.table("notificacoes")
            .select("*")
            .eq("usuario_id", current_user["id"])
            .order("criado_em", desc=True)
            .limit(30)
            .execute().data
        )
        return _success({"notificacoes": notificacoes})
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/notificacoes/<notificacao_id>/ler", methods=["PATCH"])
@token_required
def marcar_notificacao_lida(current_user, notificacao_id):
    db = get_user_supabase()
    try:
        upd = (
            db.table("notificacoes")
            .update({"lida": True})
            .eq("id", notificacao_id)
            .eq("usuario_id", current_user["id"])
            .execute()
        )
        if not upd.data:
            return _error("Notificação não encontrada.", 404)
        return _success(upd.data[0])
    except Exception as e:
        return _error(str(e), 500)



@app.route("/api/aluno/missoes/<missao_id>/perguntas", methods=["POST"])
@token_required
def enviar_pergunta_missao(current_user, missao_id):
    """
    Permite ao aluno enviar uma dúvida sobre uma missão específica.
    """
    db = get_user_supabase()
    aluno_id = current_user["id"]

    body = request.get_json() or {}
    texto = (body.get("texto") or "").strip()

    if not texto:
        return _error("O texto da pergunta não pode estar vazio.", 400)

    try:
        missao_r = (
            db.table("missoes")
            .select("id, sala_id, titulo")
            .eq("id", missao_id)
            .execute()
        )
        if not missao_r.data:
            return _error("Missão não encontrada.", 404)
        missao = missao_r.data[0]

        if _get_vinculo_aluno(db, aluno_id) != missao["sala_id"]:
            return _error("Acesso negado.", 403)

        r = db.table("missao_perguntas").insert({
            "missao_id": missao_id,
            "aluno_id": aluno_id,
            "texto": texto,
            "status": "pendente"
        }).execute()

        sala_r = db.table("salas").select("professor_id").eq("id", missao["sala_id"]).execute()
        if sala_r.data:
            professor_id = sala_r.data[0]["professor_id"]
            _criar_notificacao(
                db, professor_id,
                "Nova dúvida em missão",
                f"{current_user['nome']} enviou uma dúvida na missão \"{missao['titulo']}\".",
                link=f"/professor/salas/{missao['sala_id']}/perguntas"
            )

        return _success(r.data[0], 201)

    except Exception as e:
        return _error(str(e), 500)

# =============================================================================
# PROFESSOR — PERGUNTAS / DÚVIDAS DOS ALUNOS
# =============================================================================

@app.route("/api/professor/salas/<sala_id>/perguntas", methods=["GET"])
@token_required
@professor_required
def listar_perguntas_sala(current_user, sala_id):
    """
    Lista as perguntas dos alunos enviadas para a sala informada.
    Suporta filtro por status ('pendente', 'respondida') e/ou por missao_id.
    """
    db = get_user_supabase()
    if not _sala_do_professor(db, sala_id, current_user["id"]):
        return _error("Sala não encontrada ou sem permissão.", 404)

    status_filtro = request.args.get("status", "").strip().lower()
    missao_filtro = request.args.get("missao_id", "").strip()

    missoes_r = (
        db.table("missoes")
        .select("id, titulo, ordem")
        .eq("sala_id", sala_id)
        .order("ordem")
        .execute()
        .data
    )
    if not missoes_r:
        return _success({"perguntas": [], "missoes": []})

    missao_ids = [m["id"] for m in missoes_r]
    missoes_map = {m["id"]: m["titulo"] for m in missoes_r}

    q = (
        db.table("missao_perguntas")
        .select("*, perfis(id, nome, email)")
        .in_("missao_id", missao_ids)
        .order("criado_em", desc=True)
    )

    if status_filtro in ("pendente", "respondida"):
        q = q.eq("status", status_filtro)

    if missao_filtro and missao_filtro in missao_ids:
        q = q.eq("missao_id", missao_filtro)

    perguntas_raw = q.execute().data or []

    perguntas = []
    for p in perguntas_raw:
        aluno_perfil = p.get("perfis") or {}
        perguntas.append({
            "id": p["id"],
            "missao_id": p["missao_id"],
            "titulo_missao": missoes_map.get(p["missao_id"], "—"),
            "aluno_id": p["aluno_id"],
            "aluno_nome": aluno_perfil.get("nome", "Aluno desconhecido"),
            "aluno_email": aluno_perfil.get("email", ""),
            "texto": p["texto"],
            "resposta": p.get("resposta"),
            "status": p.get("status", "pendente"),
            "criado_em": p.get("criado_em"),
            "respondido_em": p.get("respondido_em"),
        })

    return _success({
        "perguntas": perguntas,
        "missoes": missoes_r,
        "resumo": {
            "total": len(perguntas),
            "pendentes": sum(1 for p in perguntas if p["status"] == "pendente"),
            "respondidas": sum(1 for p in perguntas if p["status"] == "respondida"),
        }
    })


@app.route("/api/professor/perguntas/<pergunta_id>/responder", methods=["PATCH"])
@token_required
@professor_required
def responder_pergunta(current_user, pergunta_id):
    """
    Permite ao professor responder ou editar a resposta a uma dúvida enviada por um aluno.
    Atualiza o texto da resposta, muda o status para 'respondida' e notifica o aluno.
    """
    db = get_user_supabase()
    professor_id = current_user["id"]

    body = request.get_json() or {}
    resposta_texto = (body.get("resposta") or "").strip()

    if not resposta_texto:
        return _error("O texto da resposta não pode estar vazio.", 400)

    try:
        pergunta_r = (
            db.table("missao_perguntas")
            .select("*, missoes(id, titulo, sala_id)")
            .eq("id", pergunta_id)
            .execute()
        )
        if not pergunta_r.data:
            return _error("Pergunta não encontrada.", 404)

        pergunta = pergunta_r.data[0]
        missao = pergunta.get("missoes") or {}
        sala_id = missao.get("sala_id")

        if not sala_id or not _sala_do_professor(db, sala_id, professor_id):
            return _error("Você não tem permissão para responder a esta pergunta.", 403)

        agora = datetime.now(timezone.utc).isoformat()
        upd = (
            db.table("missao_perguntas")
            .update({
                "resposta": resposta_texto,
                "status": "respondida",
                "respondido_em": agora,
            })
            .eq("id", pergunta_id)
            .execute()
        )

        if not upd.data:
            return _error("Não foi possível atualizar a pergunta.", 500)

        pergunta_atualizada = upd.data[0]

        _criar_notificacao(
            db,
            pergunta["aluno_id"],
            "Sua dúvida foi respondida!",
            f"O professor respondeu à sua pergunta na missão \"{missao.get('titulo', '')}\".",
            link=f"/aluno/missoes/{pergunta['missao_id']}"
        )

        return _success({
            "message": "Resposta enviada com sucesso!",
            "pergunta": pergunta_atualizada,
        })

    except Exception as e:
        return _error(str(e), 500)

# =============================================================================
# ALUNO — ENVIAR DÚVIDA SOBRE UMA MISSÃO
# =============================================================================

@app.route("/api/aluno/missoes/<missao_id>/perguntas", methods=["GET"])
@token_required
def listar_perguntas_aluno_missao(current_user, missao_id):
    """
    Lista as perguntas enviadas pelo próprio aluno para uma missão específica
    (ou de toda a turma/sala, dependendo do contexto da interface),
    incluindo o status e a resposta do professor, se houver.
    """
    db = get_user_supabase()
    aluno_id = current_user["id"]

    try:
        missao_r = (
            db.table("missoes")
            .select("id, sala_id, titulo")
            .eq("id", missao_id)
            .execute()
        )
        if not missao_r.data:
            return _error("Missão não encontrada.", 404)
        
        missao = missao_r.data[0]

        if _get_vinculo_aluno(db, aluno_id) != missao["sala_id"]:
            return _error("Acesso negado.", 403)

        perguntas = (
            db.table("missao_perguntas")
            .select("id, texto, resposta, status, criado_em, respondido_em")
            .eq("missao_id", missao_id)
            .eq("aluno_id", aluno_id)
            .order("criado_em", desc=True)
            .execute()
            .data
        )

        return _success({
            "missao_id": missao_id,
            "titulo_missao": missao["titulo"],
            "perguntas": perguntas or []
        })

    except Exception as e:
        return _error(str(e), 500)


_AVATARES_PERMITIDOS = {
    "lilas-astronauta",
    "verde-cientista",
    "azul-artista",
    "turquesa-leitor",
    "lilas-engenheiro",
    "verde-astronauta",
    "azul-explorador",
    "turquesa-astronauta"
}

@app.route("/api/perfil/avatar", methods=["PATCH"])
@token_required
def atualizar_avatar(current_user):
    """
    Atualiza o avatar_id do usuário autenticado após validar contra a lista permitida.
    """
    db = get_user_supabase()
    body = request.get_json() or {}
    avatar_id = (body.get("avatar_id") or "").strip()

    if not avatar_id or avatar_id not in _AVATARES_PERMITIDOS:
        permitidos_str = ", ".join(sorted(_AVATARES_PERMITIDOS))
        return _error(f"Avatar inválido. Escolha um dos seguintes: {permitidos_str}.", 400)

    try:
        upd = (
            db.table("perfis")
            .update({"avatar_id": avatar_id})
            .eq("id", current_user["id"])
            .execute()
        )

        if not upd.data:
            return _error("Não foi possível atualizar o avatar.", 403)

        return _success({
            "avatar_id": avatar_id
        })
    except Exception as e:
        return _error(str(e), 500)

@app.route("/api/perfil", methods=["GET"])
@token_required
def ver_perfil(current_user):
    db = get_user_supabase()
    r = (
        db.table("perfis")
        .select("id, nome, email, role, xp, avatar_id") # <-- Adicionado avatar_id aqui
        .eq("id", current_user["id"])
        .execute()
    )
    if not r.data:
        return _error("Perfil não encontrado.", 404)
    return _success(r.data[0])

# =============================================================================
# PROF/ALUNO — GERAR LINK E ACESSAR SALA
# =============================================================================
@app.route("/api/professor/salas/<sala_id>/convite", methods=["GET"])
@token_required
@professor_required
def gerar_convite_sala(current_user, sala_id):
    db = get_user_supabase()

    sala = _sala_do_professor(
        db,
        sala_id,
        current_user["id"]
    )

    if not sala:
        return _error(
            "Sala não encontrada ou sem permissão.",
            404
        )

    codigo = sala.get("codigo_acesso")

    if not codigo:
        return _error(
            "Esta sala não possui código de acesso.",
            400
        )

    frontend_origin = os.getenv(
        "FRONTEND_ORIGIN",
        "http://localhost:3000"
    ).rstrip("/")

    link_convite = f"{frontend_origin}/entrar-sala/{codigo}"

    return _success({
        "sala_id": sala_id,
        "nome": sala["nome"],
        "codigo_acesso": codigo,
        "link_convite": link_convite
    })


# =============================================================================
# SEÇÃO NOVA — CICLO DE VIDA DA TENTATIVA DE PROVA (quiz_tentativa)
# Adicionado conforme AstroLearn-Pendencias-Quizzes-Yan.pdf e as decisões
# respondidas pela Maya. Não altera nem remove nenhuma rota legada acima
# (responder_quiz, ver_quiz_aluno, quiz_progress continuam intactas).
# =============================================================================
# =============================================================================
# ALUNO — CICLO DE VIDA DA TENTATIVA DE PROVA (quiz_tentativa)
#
# Substitui o fluxo "tudo de uma vez" de responder_quiz/ver_quiz_aluno para
# quizzes do tipo 'avaliativo' com controle de tempo/guia. Mantém
# responder_quiz/ver_quiz_aluno e quiz_progress intactos (histórico legado).
#
# ✅ Atualizado com as respostas da Maya (ver AstroLearn-Pendencias-Quizzes-
#    Yan + documento de decisões respondido):
#     - Avaliativo: 1 tentativa; nova tentativa só via autorização do
#       professor (POST .../autorizar-nova-tentativa, em patch_decisoes_maya.py)
#     - Treino: tentativas ilimitadas (quiz.tentativas_permitidas = NULL)
#     - Revisão liberada ao finalizar a PRÓPRIA tentativa (ao_finalizar) — confirmado
#     - Prova sem nota conta como "sem nota" (fora do cálculo), nunca zero;
#       o professor decide depois (zero / justificar / nova tentativa) —
#       ver patch_decisoes_maya.py
#     - Expiração tratada em código (sem pg_cron) — ver _expirar_se_vencida — confirmado
# =============================================================================
import secrets


# -----------------------------------------------------------------------------
# HELPERS DE NEGÓCIO — CAMADA 2 (posse/estado), além do RLS
# -----------------------------------------------------------------------------
def _quiz_da_sala_aluno(db, quiz_id, aluno_id):
    """
    Retorna o quiz (com todas as colunas novas) se o aluno estiver
    matriculado na sala dele, senão None. Centraliza a checagem de posse
    para todas as rotas de tentativa abaixo.
    """
    sala_id = _get_vinculo_aluno(db, aluno_id)
    if not sala_id:
        return None, None
    quiz_r = (
        db.table("quiz")
        .select("*")
        .eq("id", quiz_id)
        .eq("sala_id", sala_id)
        .execute()
    )
    if not quiz_r.data:
        return None, None
    return quiz_r.data[0], sala_id


def _tentativa_do_aluno(db, tentativa_id, aluno_id):
    """
    Busca uma quiz_tentativa garantindo que pertence ao aluno autenticado.
    Embutido: dados do quiz (para checar duracao_minutos, janela, etc.).
    """
    r = (
        db.table("quiz_tentativa")
        .select("*, quiz(*)")
        .eq("id", tentativa_id)
        .eq("aluno_id", aluno_id)
        .execute()
    )
    return r.data[0] if r.data else None


def _calcular_expires_at(quiz, iniciado_em_dt):
    """
    expires_at = iniciado_em + duracao_minutos (se houver).
    Se o quiz tiver janela_fecha_em, o vencimento real é o MENOR entre os
    dois (regra da seção 03 do relatório). NULL = sem limite de tempo.
    """
    candidatos = []
    duracao = quiz.get("duracao_minutos")
    if duracao:
        from datetime import timedelta
        candidatos.append(iniciado_em_dt + timedelta(minutes=duracao))

    janela_fecha = _parse_dt(quiz.get("janela_fecha_em"))
    if janela_fecha:
        candidatos.append(janela_fecha)

    if not candidatos:
        return None
    return min(candidatos)


def _corrigir_itens_servidor(db, tentativa_id, quiz_id):
    """
    Recalcula, a partir de quiz_resposta_item + question (gabarito), os
    agregados de uma tentativa: acertos, erros, em_branco, nota (0-100).
    Sempre lido do servidor — nunca aceitar nota/acertos vindos do cliente
    (seção 05: "Cronômetro e correção no servidor").

    Retorna dict: {"acertos":.., "erros":.., "em_branco":.., "nota":.., "total":..}
    """
    perguntas = (
        db.table("question")
        .select("id, correct_answer")
        .eq("quiz_id", quiz_id)
        .execute().data or []
    )
    total = len(perguntas)
    if total == 0:
        return {"acertos": 0, "erros": 0, "em_branco": 0, "nota": 0.0, "total": 0}

    gabarito = {p["id"]: str(p.get("correct_answer") or "").strip().lower() for p in perguntas}

    respostas = (
        db.table("quiz_resposta_item")
        .select("question_id, alternativa_marcada")
        .eq("tentativa_id", tentativa_id)
        .execute().data or []
    )
    respondidas = {r["question_id"]: r.get("alternativa_marcada") for r in respostas}

    acertos = 0
    em_branco = 0
    for qid, correta in gabarito.items():
        marcada = respondidas.get(qid)
        if not marcada:
            em_branco += 1
        elif str(marcada).strip().lower() == correta:
            acertos += 1

    erros = total - acertos - em_branco
    nota = round((acertos / total) * 100, 2) if total > 0 else 0.0

    return {"acertos": acertos, "erros": erros, "em_branco": em_branco, "nota": nota, "total": total}


def _marcar_itens_corretos(db, tentativa_id, quiz_id):
    """
    Atualiza quiz_resposta_item.correta/pontuacao para cada item já
    gravado, com base no gabarito — usado na finalização, para a revisão
    por item do aluno e a análise por questão do professor (seção 04).
    """
    perguntas = (
        db.table("question")
        .select("id, correct_answer")
        .eq("quiz_id", quiz_id)
        .execute().data or []
    )
    gabarito = {p["id"]: str(p.get("correct_answer") or "").strip().lower() for p in perguntas}

    respostas = (
        db.table("quiz_resposta_item")
        .select("id, question_id, alternativa_marcada")
        .eq("tentativa_id", tentativa_id)
        .execute().data or []
    )
    for r in respostas:
        correta_gabarito = gabarito.get(r["question_id"])
        marcada = str(r.get("alternativa_marcada") or "").strip().lower() or None
        correta = bool(marcada and correta_gabarito and marcada == correta_gabarito)
        db.table("quiz_resposta_item").update({
            "correta": correta,
            "pontuacao": 1 if correta else 0,
        }).eq("id", r["id"]).execute()


def _finalizar_tentativa(db, tentativa, motivo):
    """
    Finalização ATÔMICA e IDEMPOTENTE (seção 05 do relatório):
      - Se já estiver 'finalizada', retorna o estado atual sem reprocessar
        (requisições repetidas, vencimento e envio simultâneo => 1 resultado).
      - Corrige no servidor, grava agregados em quiz_tentativa e marca cada
        item com correta/pontuacao.
      - O UPDATE com .eq("status", "em_andamento") funciona como trava:
        se duas requisições chegarem "ao mesmo tempo", só uma delas
        encontra a linha ainda em_andamento e grava; a outra recebe 0 linhas
        afetadas e cai no fallback de releitura abaixo.
    """
    if tentativa["status"] == "finalizada":
        return tentativa, False  # já finalizada — idempotente, nada a fazer

    quiz_id = tentativa["quiz_id"]
    tentativa_id = tentativa["id"]

    resultado = _corrigir_itens_servidor(db, tentativa_id, quiz_id)

    upd = (
        db.table("quiz_tentativa")
        .update({
            "status": "finalizada",
            "finalizado_em": datetime.now(timezone.utc).isoformat(),
            "motivo_encerramento": motivo,
            "nota": resultado["nota"],
            "acertos": resultado["acertos"],
            "erros": resultado["erros"],
            "em_branco": resultado["em_branco"],
        })
        .eq("id", tentativa_id)
        .eq("status", "em_andamento")  # trava de concorrência
        .execute()
    )

    if not upd.data:
        # Outra requisição já finalizou primeiro — relê o estado definitivo.
        releitura = db.table("quiz_tentativa").select("*").eq("id", tentativa_id).execute()
        return (releitura.data[0] if releitura.data else tentativa), False

    _marcar_itens_corretos(db, tentativa_id, quiz_id)

    tentativa_final = upd.data[0]
    return tentativa_final, True


def _expirar_se_vencida(db, tentativa):
    """
    Checagem de expiração "sob demanda": toda rota que lê ou escreve uma
    tentativa chama isto primeiro. Se o relógio do SERVIDOR já passou de
    expires_at e a tentativa ainda está em_andamento, finaliza agora com
    motivo_encerramento='tempo_esgotado', usando o que já estiver salvo
    (itens respondidos até então) — nunca depende do navegador do aluno
    estar aberto (seção 03: "mesmo se a guia estiver fechada").

    Decisão de arquitetura (sem pg_cron, por escolha do time): não existe
    um job de fundo rodando sozinho; a expiração é "preguiçosa" e dispara
    no primeiro acesso de QUALQUER parte (aluno OU professor) após o
    vencimento. Isso cobre a dashboard do professor (que lista tentativas)
    e qualquer rota do aluno, então a janela sem consolidação é pequena,
    mas não é zero em teoria (prova sem nenhum acesso após expirar só
    consolida no próximo acesso). Se isso virar um problema em produção,
    promover para pg_cron é uma troca pequena — a lógica de finalização
    já está isolada em _finalizar_tentativa.
    """
    if tentativa["status"] != "em_andamento":
        return tentativa

    expires_at = _parse_dt(tentativa.get("expires_at"))
    if not expires_at:
        return tentativa  # sem limite de tempo

    if datetime.now(timezone.utc) >= expires_at:
        tentativa_final, _ = _finalizar_tentativa(db, tentativa, "tempo_esgotado")
        return tentativa_final

    return tentativa


def _serializar_tentativa_aluno(tentativa, incluir_gabarito=False):
    """
    Remove campos sensíveis do servidor que o aluno não deve enxergar
    enquanto a tentativa está em_andamento. incluir_gabarito só deve ser
    True depois de finalizada (chamado pela rota de revisão).
    """
    base = {
        "id": tentativa["id"],
        "quiz_id": tentativa["quiz_id"],
        "status": tentativa["status"],
        "numero_tentativa": tentativa["numero_tentativa"],
        "iniciado_em": tentativa["iniciado_em"],
        "expires_at": tentativa.get("expires_at"),
        "finalizado_em": tentativa.get("finalizado_em"),
        "motivo_encerramento": tentativa.get("motivo_encerramento"),
    }
    if incluir_gabarito and tentativa["status"] == "finalizada":
        base.update({
            "nota": tentativa.get("nota"),
            "acertos": tentativa.get("acertos"),
            "erros": tentativa.get("erros"),
            "em_branco": tentativa.get("em_branco"),
        })
    return base


# -----------------------------------------------------------------------------
# GET /api/aluno/quiz/<quiz_id>/tentativa
# Estado atual do aluno nesta prova: nunca iniciou / em andamento / finalizada.
# Tela de "antes de começar" (seção 03) usa isto para decidir o que mostrar.
# -----------------------------------------------------------------------------
@app.route("/api/aluno/quiz/<quiz_id>/tentativa", methods=["GET"])
@token_required
def ver_estado_tentativa_quiz(current_user, quiz_id):
    db = get_user_supabase()
    aluno_id = current_user["id"]

    if not _uuid_valido(quiz_id):
        return _error("ID do questionário inválido.", 400)

    quiz, _ = _quiz_da_sala_aluno(db, quiz_id, aluno_id)
    if not quiz:
        return _error("Quiz não encontrado ou sem acesso.", 404)

    if not quiz.get("publicado_em"):
        return _error("Esta prova ainda não foi publicada pelo professor.", 403)

    tentativas_r = (
        db.table("quiz_tentativa")
        .select("*")
        .eq("aluno_id", aluno_id)
        .eq("quiz_id", quiz_id)
        .order("numero_tentativa", desc=True)
        .execute()
    )
    tentativas = tentativas_r.data or []

    tentativa_ativa = next((t for t in tentativas if t["status"] == "em_andamento"), None)
    if tentativa_ativa:
        tentativa_ativa = _expirar_se_vencida(db, tentativa_ativa)

    finalizadas = [t for t in tentativas if t["status"] == "finalizada"]

    # Mesma regra de limite usada em iniciar_tentativa_quiz: NULL/None em
    # tentativas_permitidas significa ilimitado (treino), nunca "0 permitidas".
    # Comparar len(...) diretamente com None levantaria TypeError em Python 3.
    limite_tentativas = quiz.get("tentativas_permitidas", 1)
    pode_iniciar_nova = (
        limite_tentativas is None or len(tentativas) < limite_tentativas
    )

    return _success({
        "quiz": {
            "id": quiz["id"],
            "titulo": quiz["titulo"],
            "tipo": quiz["tipo"],
            "duracao_minutos": quiz.get("duracao_minutos"),
            "encerrar_ao_sair_guia": quiz.get("encerrar_ao_sair_guia"),
            "tentativas_permitidas": quiz.get("tentativas_permitidas", 1),
        },
        "tentativa_em_andamento": (
            _serializar_tentativa_aluno(tentativa_ativa) if tentativa_ativa else None
        ),
        "tentativas_finalizadas": [
            _serializar_tentativa_aluno(t, incluir_gabarito=True) for t in finalizadas
        ],
        "pode_iniciar_nova": pode_iniciar_nova and tentativa_ativa is None,
    })


# -----------------------------------------------------------------------------
# POST /api/aluno/quiz/<quiz_id>/iniciar
# Ação explícita "Iniciar prova" (seção 03): só aqui o cronômetro começa.
# Abrir a tela de detalhes (rota acima) NÃO inicia nada.
# -----------------------------------------------------------------------------
@app.route("/api/aluno/quiz/<quiz_id>/iniciar", methods=["POST"])
@token_required
def iniciar_tentativa_quiz(current_user, quiz_id):
    db = get_user_supabase()
    aluno_id = current_user["id"]

    if not _uuid_valido(quiz_id):
        return _error("ID do questionário inválido.", 400)

    quiz, sala_id = _quiz_da_sala_aluno(db, quiz_id, aluno_id)
    if not quiz:
        return _error("Quiz não encontrado ou sem acesso.", 404)

    if not quiz.get("publicado_em"):
        return _error("Esta prova ainda não foi publicada pelo professor.", 403)

    agora = datetime.now(timezone.utc)

    # Janela de aplicação, se definida (seção 03 — proposta adicional)
    janela_abre = _parse_dt(quiz.get("janela_abre_em"))
    janela_fecha = _parse_dt(quiz.get("janela_fecha_em"))
    if janela_abre and agora < janela_abre:
        return _error("Esta prova ainda não está disponível para início.", 403)
    if janela_fecha and agora >= janela_fecha:
        return _error("O prazo para iniciar esta prova já encerrou.", 403)

    perguntas = (
        db.table("question").select("id").eq("quiz_id", quiz_id).execute().data or []
    )
    if not perguntas:
        return _error("Este quiz não possui perguntas.", 400)

    # Já existe tentativa ativa? (o índice único parcial do banco também
    # protege contra concorrência; esta checagem só dá uma mensagem melhor)
    existentes_r = (
        db.table("quiz_tentativa")
        .select("*")
        .eq("aluno_id", aluno_id)
        .eq("quiz_id", quiz_id)
        .execute()
    )
    existentes = existentes_r.data or []

    ativa = next((t for t in existentes if t["status"] == "em_andamento"), None)
    if ativa:
        ativa = _expirar_se_vencida(db, ativa)
        if ativa["status"] == "em_andamento":
            # Retoma a mesma tentativa: "ao recarregar, recuperar a mesma
            # tentativa... não gerar nova tentativa" (seção 03)
            return _success({
                "message": "Você já tem uma tentativa em andamento. Continuando de onde parou.",
                "tentativa": _serializar_tentativa_aluno(ativa),
                "retomada": True,
            })

    # --- Decisão 6/7 da Maya -------------------------------------------
    # Treino: tentativas_permitidas é NULL = ilimitado, aluno sempre pode
    # iniciar outra (cada tentativa de treino nasce independente).
    #
    # Avaliativo: tentativas_permitidas é sempre 1 aqui (backfill da
    # migração parte 3). Uma vez que o aluno tenha QUALQUER tentativa que
    # não seja 'substituida' (finalizada, expirada, ausência justificada,
    # pendente de incidente...), o autoatendimento para — uma tentativa
    # nova só nasce via POST .../autorizar-nova-tentativa do professor.
    # Isso é diferente de "limite numérico": mesmo com tentativas_permitidas
    # alto, o aluno NUNCA inicia uma 2ª tentativa de prova sozinho.
    limite = quiz.get("tentativas_permitidas")
    usadas_nao_substituidas = [t for t in existentes if t["status"] != "substituida"]

    if limite is not None and usadas_nao_substituidas:
        if quiz.get("tipo") == "avaliativo":
            return _error(
                "Você já utilizou sua tentativa nesta prova. Uma nova tentativa "
                "só pode ser autorizada pelo professor responsável.",
                409,
            )
        if len(usadas_nao_substituidas) >= limite:
            return _error(
                f"Você já utilizou todas as tentativas permitidas nesta prova ({limite}).",
                409,
            )

    finalizadas = [t for t in existentes if t["status"] in ("finalizada", "ausencia_justificada")]
    expires_at = _calcular_expires_at(quiz, agora)

    try:
        nova_r = (
            db.table("quiz_tentativa")
            .insert({
                "aluno_id": aluno_id,
                "quiz_id": quiz_id,
                "numero_tentativa": len(finalizadas) + 1,
                "status": "em_andamento",
                "iniciado_em": agora.isoformat(),
                "expires_at": expires_at.isoformat() if expires_at else None,
                "ultima_gravacao_em": agora.isoformat(),
            })
            .execute()
        )
        if not nova_r.data:
            raise RuntimeError("O banco não retornou a tentativa criada.")

        return _success({
            "message": "Prova iniciada. Boa sorte!",
            "tentativa": _serializar_tentativa_aluno(nova_r.data[0]),
            "retomada": False,
        }, 201)

    except Exception as e:
        # Colisão mais provável: índice único parcial (2 guias simultâneas
        # tentando iniciar ao mesmo tempo) — devolve mensagem amigável.
        if "uq_quiz_tentativa_ativa" in str(e).lower() or "duplicate" in str(e).lower():
            return _error("Você já tem uma tentativa em andamento nesta prova.", 409)
        app.logger.exception("Erro ao iniciar tentativa de quiz.")
        return _error("Não foi possível iniciar a prova. Tente novamente.", 500)


# -----------------------------------------------------------------------------
# GET /api/aluno/quiz-tentativa/<tentativa_id>
# Tela de realização da prova: perguntas (sem gabarito) + respostas já salvas.
# -----------------------------------------------------------------------------
@app.route("/api/aluno/quiz-tentativa/<tentativa_id>", methods=["GET"])
@token_required
def ver_tentativa_em_andamento(current_user, tentativa_id):
    db = get_user_supabase()
    aluno_id = current_user["id"]

    if not _uuid_valido(tentativa_id):
        return _error("ID da tentativa inválido.", 400)

    tentativa = _tentativa_do_aluno(db, tentativa_id, aluno_id)
    if not tentativa:
        return _error("Tentativa não encontrada ou sem acesso.", 404)

    tentativa = _expirar_se_vencida(db, tentativa)

    perguntas = (
        db.table("question")
        .select("id, question, option_a, option_b, option_c, option_d, ordem")
        .eq("quiz_id", tentativa["quiz_id"])
        .order("ordem")
        .execute().data or []
    )

    respostas_salvas = (
        db.table("quiz_resposta_item")
        .select("question_id, alternativa_marcada, salvo_em")
        .eq("tentativa_id", tentativa_id)
        .execute().data or []
    )
    respostas_idx = {r["question_id"]: r for r in respostas_salvas}

    # Nunca expor correct_answer aqui — gabarito só na revisão pós-finalização
    perguntas_sem_gabarito = []
    for p in perguntas:
        resp = respostas_idx.get(p["id"])
        perguntas_sem_gabarito.append({
            **p,
            "alternativa_marcada": resp["alternativa_marcada"] if resp else None,
            "salvo_em": resp["salvo_em"] if resp else None,
        })

    return _success({
        "tentativa": _serializar_tentativa_aluno(tentativa),
        "perguntas": perguntas_sem_gabarito,
        "total_respondidas": sum(1 for r in respostas_salvas if r.get("alternativa_marcada")),
        "total_perguntas": len(perguntas),
    })


# -----------------------------------------------------------------------------
# PATCH /api/aluno/quiz-tentativa/<tentativa_id>/item
# Salva UMA resposta por vez — não depende do envio final (seção 03).
# Idempotente: reenviar a mesma pergunta só atualiza a alternativa marcada.
# -----------------------------------------------------------------------------
@app.route("/api/aluno/quiz-tentativa/<tentativa_id>/item", methods=["PATCH"])
@token_required
def salvar_item_tentativa(current_user, tentativa_id):
    db = get_user_supabase()
    aluno_id = current_user["id"]

    if not _uuid_valido(tentativa_id):
        return _error("ID da tentativa inválido.", 400)

    tentativa = _tentativa_do_aluno(db, tentativa_id, aluno_id)
    if not tentativa:
        return _error("Tentativa não encontrada ou sem acesso.", 404)

    tentativa = _expirar_se_vencida(db, tentativa)
    if tentativa["status"] != "em_andamento":
        return _error(
            "Esta tentativa já foi encerrada. Novas respostas não são aceitas.",
            409,
        )

    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _error("Envie os dados em formato JSON.", 400)

    question_id = body.get("question_id")
    if not _uuid_valido(question_id) or not question_id:
        return _error("ID da pergunta inválido.", 400)

    alternativa = body.get("alternativa_marcada")
    # None/"" = item em branco (o aluno pode desmarcar uma resposta)
    if alternativa is not None:
        alternativa = str(alternativa).strip().lower()
        if alternativa not in ("a", "b", "c", "d", ""):
            return _error("Alternativa inválida. Use a, b, c, d ou vazio.", 400)
        if alternativa == "":
            alternativa = None

    pergunta_r = (
        db.table("question")
        .select("id")
        .eq("id", question_id)
        .eq("quiz_id", tentativa["quiz_id"])
        .execute()
    )
    if not pergunta_r.data:
        return _error("Esta pergunta não pertence a esta prova.", 404)

    agora = datetime.now(timezone.utc).isoformat()
    try:
        # upsert manual (a tabela tem UNIQUE(tentativa_id, question_id))
        existente_r = (
            db.table("quiz_resposta_item")
            .select("id")
            .eq("tentativa_id", tentativa_id)
            .eq("question_id", question_id)
            .execute()
        )
        if existente_r.data:
            item_r = (
                db.table("quiz_resposta_item")
                .update({"alternativa_marcada": alternativa, "atualizado_em": agora})
                .eq("id", existente_r.data[0]["id"])
                .execute()
            )
        else:
            item_r = (
                db.table("quiz_resposta_item")
                .insert({
                    "tentativa_id": tentativa_id,
                    "question_id": question_id,
                    "alternativa_marcada": alternativa,
                    "salvo_em": agora,
                    "atualizado_em": agora,
                })
                .execute()
            )

        if not item_r.data:
            raise RuntimeError("O banco não confirmou o salvamento do item.")

        db.table("quiz_tentativa").update({"ultima_gravacao_em": agora}).eq("id", tentativa_id).execute()

        return _success({
            "message": "Resposta salva.",
            "question_id": question_id,
            "alternativa_marcada": alternativa,
            "salvo_em": agora,
        })

    except Exception:
        app.logger.exception("Erro ao salvar item de resposta.")
        return _error("Não foi possível salvar esta resposta. Tente novamente.", 500)


# -----------------------------------------------------------------------------
# POST /api/aluno/quiz-tentativa/<tentativa_id>/ocorrencia
# Evento técnico vindo do front (visibilitychange, blur, offline/reconexão).
# Nunca trata o evento como prova de fraude (seção 04/05).
# -----------------------------------------------------------------------------
@app.route("/api/aluno/quiz-tentativa/<tentativa_id>/ocorrencia", methods=["POST"])
@token_required
def registrar_ocorrencia_tentativa(current_user, tentativa_id):
    db = get_user_supabase()
    aluno_id = current_user["id"]

    if not _uuid_valido(tentativa_id):
        return _error("ID da tentativa inválido.", 400)

    tentativa = _tentativa_do_aluno(db, tentativa_id, aluno_id)
    if not tentativa:
        return _error("Tentativa não encontrada ou sem acesso.", 404)

    body = request.get_json(silent=True) or {}
    tipo_evento = (body.get("tipo_evento") or "").strip()
    if not tipo_evento:
        return _error("Informe o tipo do evento.", 400)

    horario_dispositivo = _parse_dt(body.get("horario_dispositivo"))
    quiz = tentativa.get("quiz") or {}

    tentativa_atual = _expirar_se_vencida(db, tentativa)

    decisao = "aviso_registrado"
    if (
        tentativa_atual["status"] == "em_andamento"
        and quiz.get("encerrar_ao_sair_guia")
        and tipo_evento == "visibilitychange"
    ):
        # Regra: página oculta + encerrar_ao_sair_guia ativo => encerra já.
        # "Um evento blur isolado não deve ser usado como prova de troca de
        # guia" (seção 05) — por isso só 'visibilitychange' encerra aqui;
        # 'blur' e outros tipos só ficam registrados como aviso.
        _finalizar_tentativa(db, tentativa_atual, "saida_guia")
        decisao = "tentativa_encerrada"

    try:
        db.table("quiz_ocorrencia").insert({
            "tentativa_id": tentativa_id,
            "tipo_evento": tipo_evento,
            "horario_dispositivo": horario_dispositivo.isoformat() if horario_dispositivo else None,
            "decisao_aplicada": decisao,
            "detalhes": body.get("detalhes"),
        }).execute()
    except Exception:
        app.logger.exception("Erro ao registrar ocorrência de tentativa.")
        # Não falha a requisição por causa do log de ocorrência — mas o
        # encerramento (se houve) já foi aplicado acima.

    return _success({"decisao_aplicada": decisao})


# -----------------------------------------------------------------------------
# POST /api/aluno/quiz-tentativa/<tentativa_id>/finalizar
# Envio voluntário do aluno. Idempotente: reenviar não duplica nem recalcula
# diferente (seção 05).
# -----------------------------------------------------------------------------
@app.route("/api/aluno/quiz-tentativa/<tentativa_id>/finalizar", methods=["POST"])
@token_required
def finalizar_tentativa_aluno(current_user, tentativa_id):
    db = get_user_supabase()
    aluno_id = current_user["id"]

    if not _uuid_valido(tentativa_id):
        return _error("ID da tentativa inválido.", 400)

    tentativa = _tentativa_do_aluno(db, tentativa_id, aluno_id)
    if not tentativa:
        return _error("Tentativa não encontrada ou sem acesso.", 404)

    tentativa = _expirar_se_vencida(db, tentativa)

    tentativa_final, foi_finalizada_agora = _finalizar_tentativa(db, tentativa, "envio_aluno")

    mensagem = (
        f"Prova concluída! Você acertou {tentativa_final.get('acertos', 0)}/"
        f"{tentativa_final.get('acertos', 0) + tentativa_final.get('erros', 0) + tentativa_final.get('em_branco', 0)}."
        if foi_finalizada_agora else
        "Esta tentativa já havia sido finalizada."
    )

    return _success({
        "message": mensagem,
        "tentativa": _serializar_tentativa_aluno(tentativa_final, incluir_gabarito=True),
    })


# -----------------------------------------------------------------------------
# GET /api/aluno/quiz-tentativa/<tentativa_id>/revisao
# Gabarito completo — só depois de finalizada. Antes disso, 409 (nada de
# "resultado parcial" — seção 03: "nenhuma consulta deve entregar gabarito
# ou resultado parcial" antes da conclusão confirmada pelo servidor).
# -----------------------------------------------------------------------------
@app.route("/api/aluno/quiz-tentativa/<tentativa_id>/revisao", methods=["GET"])
@token_required
def ver_revisao_tentativa(current_user, tentativa_id):
    db = get_user_supabase()
    aluno_id = current_user["id"]

    if not _uuid_valido(tentativa_id):
        return _error("ID da tentativa inválido.", 400)

    tentativa = _tentativa_do_aluno(db, tentativa_id, aluno_id)
    if not tentativa:
        return _error("Tentativa não encontrada ou sem acesso.", 404)

    tentativa = _expirar_se_vencida(db, tentativa)

    if tentativa["status"] != "finalizada":
        return _error(
            "A revisão só fica disponível depois que a tentativa é finalizada.",
            409,
        )

    perguntas = (
        db.table("question")
        .select("id, question, option_a, option_b, option_c, option_d, correct_answer, ordem")
        .eq("quiz_id", tentativa["quiz_id"])
        .order("ordem")
        .execute().data or []
    )

    respostas = (
        db.table("quiz_resposta_item")
        .select("question_id, alternativa_marcada, correta")
        .eq("tentativa_id", tentativa_id)
        .execute().data or []
    )
    respostas_idx = {r["question_id"]: r for r in respostas}

    revisao = []
    for p in perguntas:
        resp = respostas_idx.get(p["id"])
        revisao.append({
            "question_id": p["id"],
            "enunciado": p["question"],
            "opcoes": {
                "a": p["option_a"], "b": p["option_b"],
                "c": p["option_c"], "d": p["option_d"],
            },
            "alternativa_marcada": resp["alternativa_marcada"] if resp else None,
            "correta_gabarito": p["correct_answer"],
            "acertou": bool(resp and resp.get("correta")),
            "ordem": p["ordem"],
        })

    return _success({
        "tentativa": _serializar_tentativa_aluno(tentativa, incluir_gabarito=True),
        "revisao": revisao,
    })

# =============================================================================
# PROFESSOR — CONSULTA E ANÁLISE DE TENTATIVAS (quiz_tentativa)
# =============================================================================


def _quiz_do_professor(db, quiz_id, professor_id):
    """Retorna o quiz se pertencer a uma sala do professor, senão None."""
    quiz_r = db.table("quiz").select("*").eq("id", quiz_id).execute()
    if not quiz_r.data:
        return None
    quiz = quiz_r.data[0]
    if not _sala_do_professor(db, quiz["sala_id"], professor_id):
        return None
    return quiz


# -----------------------------------------------------------------------------
# GET /api/professor/quiz/<quiz_id>/tentativas
# Visão da turma: quem iniciou, quem concluiu, quem está pendente.
# "Avaliações da turma por semestre; quantidade de alunos, tentativas
# iniciadas, concluídas e pendentes" (seção 02 — dashboard do professor)
# -----------------------------------------------------------------------------
@app.route("/api/professor/quiz/<quiz_id>/tentativas", methods=["GET"])
@token_required
@professor_required
def listar_tentativas_quiz(current_user, quiz_id):
    db = get_user_supabase()

    if not _uuid_valido(quiz_id):
        return _error("ID do questionário inválido.", 400)

    quiz = _quiz_do_professor(db, quiz_id, current_user["id"])
    if not quiz:
        return _error("Quiz não encontrado ou sem permissão.", 404)

    alunos_r = (
        db.table("aluno_salas")
        .select("perfis(id, nome)")
        .eq("sala_id", quiz["sala_id"])
        .execute()
    )
    alunos = [item["perfis"] for item in (alunos_r.data or []) if item.get("perfis")]

    tentativas_r = (
        db.table("quiz_tentativa")
        .select("*")
        .eq("quiz_id", quiz_id)
        .order("iniciado_em", desc=True)
        .execute()
    )
    tentativas = tentativas_r.data or []

    # Expira sob demanda qualquer tentativa vencida antes de reportar —
    # assim a dashboard do professor nunca mostra "em andamento" para algo
    # cujo prazo já passou (ver _expirar_se_vencida).
    tentativas_atualizadas = []
    for t in tentativas:
        if t["status"] == "em_andamento":
            t = _expirar_se_vencida(db, t)
        tentativas_atualizadas.append(t)
    tentativas = tentativas_atualizadas

    por_aluno = {}
    for t in tentativas:
        por_aluno.setdefault(t["aluno_id"], []).append(t)

    linhas = []
    sem_tentativa = 0
    em_andamento = 0
    concluidas = 0

    for aluno in alunos:
        tentativas_aluno = por_aluno.get(aluno["id"], [])
        if not tentativas_aluno:
            sem_tentativa += 1
            linhas.append({
                "aluno": aluno,
                "status": "pendente",
                "tentativas": [],
            })
            continue

        tem_andamento = any(t["status"] == "em_andamento" for t in tentativas_aluno)
        tem_finalizada = any(t["status"] == "finalizada" for t in tentativas_aluno)

        if tem_andamento:
            em_andamento += 1
        if tem_finalizada:
            concluidas += 1

        linhas.append({
            "aluno": aluno,
            "status": "em_andamento" if tem_andamento else ("concluida" if tem_finalizada else "pendente"),
            "tentativas": [
                {
                    "id": t["id"],
                    "numero_tentativa": t["numero_tentativa"],
                    "status": t["status"],
                    "nota": t.get("nota"),
                    "acertos": t.get("acertos"),
                    "erros": t.get("erros"),
                    "em_branco": t.get("em_branco"),
                    "iniciado_em": t["iniciado_em"],
                    "finalizado_em": t.get("finalizado_em"),
                    "motivo_encerramento": t.get("motivo_encerramento"),
                }
                for t in sorted(tentativas_aluno, key=lambda x: x["numero_tentativa"])
            ],
        })

    return _success({
        "quiz": {"id": quiz["id"], "titulo": quiz["titulo"], "tipo": quiz["tipo"]},
        "resumo": {
            "total_alunos": len(alunos),
            "pendentes": sem_tentativa,
            "em_andamento": em_andamento,
            "concluidas": concluidas,
        },
        "linhas": linhas,
    })


# -----------------------------------------------------------------------------
# GET /api/professor/quiz/<quiz_id>/analise
# Análise por questão: taxa de erro, ordenada da maior para a menor, com
# distribuição de alternativas. "Questões com maior taxa de erro e acesso
# à análise de cada prova" (seção 02/04).
#
# Só considera tentativas FINALIZADAS (ver seção 04: "Separação entre
# tentativas em andamento e resultados finalizados válidos").
# -----------------------------------------------------------------------------
@app.route("/api/professor/quiz/<quiz_id>/analise", methods=["GET"])
@token_required
@professor_required
def analisar_quiz_por_questao(current_user, quiz_id):
    db = get_user_supabase()

    if not _uuid_valido(quiz_id):
        return _error("ID do questionário inválido.", 400)

    quiz = _quiz_do_professor(db, quiz_id, current_user["id"])
    if not quiz:
        return _error("Quiz não encontrado ou sem permissão.", 404)

    perguntas = (
        db.table("question")
        .select("id, question, option_a, option_b, option_c, option_d, correct_answer, ordem")
        .eq("quiz_id", quiz_id)
        .order("ordem")
        .execute().data or []
    )
    if not perguntas:
        return _success({"quiz": {"id": quiz["id"], "titulo": quiz["titulo"]}, "questoes": []})

    tentativas_finalizadas_ids = (
        db.table("quiz_tentativa")
        .select("id")
        .eq("quiz_id", quiz_id)
        .eq("status", "finalizada")
        .execute().data or []
    )
    ids_validos = {t["id"] for t in tentativas_finalizadas_ids}

    if not ids_validos:
        # Nenhuma tentativa concluída ainda — devolve estrutura vazia, sem
        # dividir por zero.
        questoes_vazias = [{
            "question_id": p["id"], "enunciado": p["question"], "ordem": p["ordem"],
            "total_respostas": 0, "acertos": 0, "erros": 0, "em_branco": 0,
            "taxa_erro": None, "distribuicao": {"a": 0, "b": 0, "c": 0, "d": 0},
        } for p in perguntas]
        return _success({
            "quiz": {"id": quiz["id"], "titulo": quiz["titulo"]},
            "questoes": questoes_vazias,
        })

    respostas = (
        db.table("quiz_resposta_item")
        .select("question_id, alternativa_marcada, correta, tentativa_id")
        .in_("tentativa_id", list(ids_validos))
        .execute().data or []
    )

    por_questao = {}
    for r in respostas:
        qid = r["question_id"]
        por_questao.setdefault(qid, []).append(r)

    questoes = []
    for p in perguntas:
        itens = por_questao.get(p["id"], [])
        total = len(itens)
        acertos = sum(1 for i in itens if i.get("correta"))
        em_branco = sum(1 for i in itens if not i.get("alternativa_marcada"))
        erros = total - acertos - em_branco
        taxa_erro = round((erros / total) * 100, 1) if total > 0 else None

        distribuicao = {"a": 0, "b": 0, "c": 0, "d": 0}
        for i in itens:
            alt = i.get("alternativa_marcada")
            if alt in distribuicao:
                distribuicao[alt] += 1

        questoes.append({
            "question_id": p["id"],
            "enunciado": p["question"],
            "ordem": p["ordem"],
            "correta_gabarito": p["correct_answer"],
            "total_respostas": total,
            "acertos": acertos,
            "erros": erros,
            "em_branco": em_branco,
            "taxa_erro": taxa_erro,
            "distribuicao": distribuicao,
        })

    # Maiores taxas de erro primeiro; questões sem nenhuma resposta ainda
    # (taxa_erro None) vão para o final, não para o topo.
    questoes.sort(key=lambda q: (q["taxa_erro"] is None, -(q["taxa_erro"] or 0)))

    return _success({
        "quiz": {"id": quiz["id"], "titulo": quiz["titulo"]},
        "total_tentativas_consideradas": len(ids_validos),
        "questoes": questoes,
    })


# -----------------------------------------------------------------------------
# GET /api/professor/quiz-tentativa/<tentativa_id>
# Visão individual: aluno, nota, cada alternativa marcada x gabarito,
# início/conclusão/motivo, ocorrências técnicas (seção 04).
# -----------------------------------------------------------------------------
@app.route("/api/professor/quiz-tentativa/<tentativa_id>", methods=["GET"])
@token_required
@professor_required
def ver_tentativa_professor(current_user, tentativa_id):
    db = get_user_supabase()

    if not _uuid_valido(tentativa_id):
        return _error("ID da tentativa inválido.", 400)

    tentativa_r = (
        db.table("quiz_tentativa")
        .select("*, perfis(id, nome, email), quiz(id, titulo, sala_id)")
        .eq("id", tentativa_id)
        .execute()
    )
    if not tentativa_r.data:
        return _error("Tentativa não encontrada.", 404)

    tentativa = tentativa_r.data[0]
    quiz = tentativa.get("quiz") or {}
    if not quiz.get("sala_id") or not _sala_do_professor(db, quiz["sala_id"], current_user["id"]):
        return _error("Você não tem permissão para ver esta tentativa.", 403)

    perguntas = (
        db.table("question")
        .select("id, question, option_a, option_b, option_c, option_d, correct_answer, ordem")
        .eq("quiz_id", quiz["id"])
        .order("ordem")
        .execute().data or []
    )
    respostas = (
        db.table("quiz_resposta_item")
        .select("question_id, alternativa_marcada, correta, salvo_em")
        .eq("tentativa_id", tentativa_id)
        .execute().data or []
    )
    respostas_idx = {r["question_id"]: r for r in respostas}

    ocorrencias = (
        db.table("quiz_ocorrencia")
        .select("*")
        .eq("tentativa_id", tentativa_id)
        .order("criado_em")
        .execute().data or []
    )

    itens = []
    for p in perguntas:
        resp = respostas_idx.get(p["id"])
        itens.append({
            "question_id": p["id"],
            "enunciado": p["question"],
            "opcoes": {"a": p["option_a"], "b": p["option_b"], "c": p["option_c"], "d": p["option_d"]},
            "correta_gabarito": p["correct_answer"],
            "alternativa_marcada": resp["alternativa_marcada"] if resp else None,
            "acertou": bool(resp and resp.get("correta")),
            "salvo_em": resp["salvo_em"] if resp else None,
            "ordem": p["ordem"],
        })

    return _success({
        "aluno": tentativa.get("perfis"),
        "quiz": {"id": quiz.get("id"), "titulo": quiz.get("titulo")},
        "tentativa": {
            "id": tentativa["id"],
            "numero_tentativa": tentativa["numero_tentativa"],
            "status": tentativa["status"],
            "nota": tentativa.get("nota"),
            "acertos": tentativa.get("acertos"),
            "erros": tentativa.get("erros"),
            "em_branco": tentativa.get("em_branco"),
            "iniciado_em": tentativa["iniciado_em"],
            "finalizado_em": tentativa.get("finalizado_em"),
            "motivo_encerramento": tentativa.get("motivo_encerramento"),
            "reaberta_por_professor_id": tentativa.get("reaberta_por_professor_id"),
            "motivo_reabertura": tentativa.get("motivo_reabertura"),
        },
        "itens": itens,
        "ocorrencias": ocorrencias,
    })


# -----------------------------------------------------------------------------
# POST /api/professor/quiz-tentativa/<tentativa_id>/reabrir
# Reabertura por incidente: AUTORIZADA (só o professor da sala) e AUDITADA
# (exige motivo em texto) — seção 05/06 do relatório.
#
# ⚠️  [A CONFIRMAR — Decisão 9 do documento enviado à Maya] por ora, QUALQUER
# professor dono da sala pode reabrir, desde que informe o motivo. Ajustar
# aqui se a decisão final exigir uma segunda aprovação ou papel diferente.
# -----------------------------------------------------------------------------
@app.route("/api/professor/quiz-tentativa/<tentativa_id>/reabrir", methods=["POST"])
@token_required
@professor_required
def reabrir_tentativa(current_user, tentativa_id):
    db = get_user_supabase()
    professor_id = current_user["id"]

    if not _uuid_valido(tentativa_id):
        return _error("ID da tentativa inválido.", 400)

    body = request.get_json(silent=True) or {}
    motivo = (body.get("motivo") or "").strip()
    if not motivo:
        return _error(
            "Informe o motivo da reabertura (obrigatório para auditoria).",
            400,
        )

    tentativa_r = (
        db.table("quiz_tentativa")
        .select("*, quiz(id, sala_id)")
        .eq("id", tentativa_id)
        .execute()
    )
    if not tentativa_r.data:
        return _error("Tentativa não encontrada.", 404)

    tentativa = tentativa_r.data[0]
    quiz = tentativa.get("quiz") or {}
    if not quiz.get("sala_id") or not _sala_do_professor(db, quiz["sala_id"], professor_id):
        return _error("Você não tem permissão para reabrir esta tentativa.", 403)

    if tentativa["status"] == "em_andamento":
        return _error("Esta tentativa já está em andamento.", 409)

    try:
        upd = (
            db.table("quiz_tentativa")
            .update({
                "status": "em_andamento",
                "finalizado_em": None,
                "motivo_encerramento": None,
                "nota": None,
                "acertos": None,
                "erros": None,
                "em_branco": None,
                "reaberta_por_professor_id": professor_id,
                "motivo_reabertura": motivo,
            })
            .eq("id", tentativa_id)
            .execute()
        )
        if not upd.data:
            return _error("Não foi possível reabrir esta tentativa.", 500)

        _criar_notificacao(
            db,
            tentativa["aluno_id"],
            "Sua tentativa foi reaberta",
            f"O professor reabriu sua tentativa na prova \"{quiz.get('titulo', '')}\". "
            f"Motivo: {motivo}",
        )

        return _success({
            "message": "Tentativa reaberta. O aluno foi notificado.",
            "tentativa": upd.data[0],
        })

    except Exception:
        app.logger.exception("Erro ao reabrir tentativa de quiz.")
        return _error("Não foi possível reabrir a tentativa. Tente novamente.", 500)

# -----------------------------------------------------------------------------
# PATCH 3 — NOVAS ROTAS DO PROFESSOR para a Decisão 4 (prova não realizada)
# -----------------------------------------------------------------------------
@app.route("/api/professor/quiz/<quiz_id>/alunos/<aluno_id>/justificar-ausencia", methods=["POST"])
@token_required
@professor_required
def justificar_ausencia_quiz(current_user, quiz_id, aluno_id):
    """
    Registra que a ausência do aluno nesta prova foi justificada: fica
    marcada no histórico, mas continua FORA do cálculo da média (não vira
    zero). Só é permitida se o aluno realmente não tiver nenhuma tentativa
    vigente (evita confundir com uma prova já respondida).
    """
    db = get_user_supabase()
    quiz = _quiz_do_professor(db, quiz_id, current_user["id"])
    if not quiz:
        return _error("Quiz não encontrado ou sem permissão.", 404)

    body = request.get_json(silent=True) or {}
    motivo = (body.get("motivo") or "").strip()
    if not motivo:
        return _error("Informe o motivo da justificativa.", 400)

    existente = (
        db.table("quiz_tentativa")
        .select("id")
        .eq("quiz_id", quiz_id)
        .eq("aluno_id", aluno_id)
        .neq("status", "substituida")
        .execute().data
    )
    if existente:
        return _error("Este aluno já possui uma tentativa registrada nesta prova.", 409)

    try:
        ins = db.table("quiz_tentativa").insert({
            "aluno_id": aluno_id,
            "quiz_id": quiz_id,
            "numero_tentativa": 1,
            "status": "ausencia_justificada",
            "motivo_encerramento": "ausencia_justificada",
            "motivo_reabertura": motivo,  # reaproveita o campo de auditoria
            "reaberta_por_professor_id": current_user["id"],
            "registrado_por_professor_id": current_user["id"],
            "finalizado_em": datetime.now(timezone.utc).isoformat(),
        }).execute()
        if not ins.data:
            return _error("Não foi possível registrar a justificativa.", 500)
        return _success({"message": "Ausência justificada. Fica fora do cálculo da média.", "tentativa": ins.data[0]})
    except Exception:
        app.logger.exception("Erro ao justificar ausência.")
        return _error("Não foi possível registrar a justificativa. Tente novamente.", 500)


@app.route("/api/professor/quiz/<quiz_id>/alunos/<aluno_id>/atribuir-zero", methods=["POST"])
@token_required
@professor_required
def atribuir_zero_quiz(current_user, quiz_id, aluno_id):
    """
    Professor registra nota 0 manualmente para um aluno que não fez a
    prova (Decisão 4: "o professor pode registrar zero"). Diferente de
    justificar ausência: ESTE resultado ENTRA no cálculo da média, com
    nota 0 — é uma decisão explícita do professor, nunca automática.
    """
    db = get_user_supabase()
    quiz = _quiz_do_professor(db, quiz_id, current_user["id"])
    if not quiz:
        return _error("Quiz não encontrado ou sem permissão.", 404)

    body = request.get_json(silent=True) or {}
    motivo = (body.get("motivo") or "").strip()
    if not motivo:
        return _error("Informe o motivo da atribuição de zero.", 400)

    existente = (
        db.table("quiz_tentativa")
        .select("id")
        .eq("quiz_id", quiz_id)
        .eq("aluno_id", aluno_id)
        .neq("status", "substituida")
        .execute().data
    )
    if existente:
        return _error("Este aluno já possui uma tentativa registrada nesta prova.", 409)

    try:
        ins = db.table("quiz_tentativa").insert({
            "aluno_id": aluno_id,
            "quiz_id": quiz_id,
            "numero_tentativa": 1,
            "status": "ausencia_justificada",  # mesmo "balde" de decisão administrativa
            "motivo_encerramento": "zero_atribuido_professor",
            "motivo_reabertura": motivo,
            "reaberta_por_professor_id": current_user["id"],
            "registrado_por_professor_id": current_user["id"],
            "nota": 0,
            "acertos": 0,
            "em_branco": 0,
            "finalizado_em": datetime.now(timezone.utc).isoformat(),
        }).execute()
        if not ins.data:
            return _error("Não foi possível atribuir a nota.", 500)
        return _success({"message": "Zero atribuído. Este resultado entra na média do aluno.", "tentativa": ins.data[0]})
    except Exception:
        app.logger.exception("Erro ao atribuir zero.")
        return _error("Não foi possível atribuir a nota. Tente novamente.", 500)


# -----------------------------------------------------------------------------
# PATCH 4 — NOVA ROTA: autorizar nova tentativa de prova (Decisões 6 e 7)
#
# Diferente de reabrir_tentativa (que volta a MESMA tentativa para
# em_andamento, usado em incidentes técnicos): aqui a tentativa anterior é
# marcada como 'substituida' (fica no histórico, não conta na média) e uma
# tentativa NOVA é criada para o aluno responder do zero.
# -----------------------------------------------------------------------------
@app.route("/api/professor/quiz-tentativa/<tentativa_id>/autorizar-nova-tentativa", methods=["POST"])
@token_required
@professor_required
def autorizar_nova_tentativa(current_user, tentativa_id):
    db = get_user_supabase()
    professor_id = current_user["id"]

    if not _uuid_valido(tentativa_id):
        return _error("ID da tentativa inválido.", 400)

    body = request.get_json(silent=True) or {}
    motivo = (body.get("motivo") or "").strip()
    if not motivo:
        return _error("Informe o motivo da nova tentativa (obrigatório para auditoria).", 400)

    tentativa_r = (
        db.table("quiz_tentativa")
        .select("*, quiz(id, sala_id, titulo)")
        .eq("id", tentativa_id)
        .execute()
    )
    if not tentativa_r.data:
        return _error("Tentativa não encontrada.", 404)

    tentativa = tentativa_r.data[0]
    quiz = tentativa.get("quiz") or {}
    if not quiz.get("sala_id") or not _sala_do_professor(db, quiz["sala_id"], professor_id):
        return _error("Você não tem permissão para autorizar esta ação.", 403)

    if tentativa["status"] == "em_andamento":
        return _error("Esta tentativa ainda está em andamento.", 409)

    try:
        # 1) Marca a anterior como substituída (fica no histórico, não
        #    entra mais na média — Decisão 7)
        upd = (
            db.table("quiz_tentativa")
            .update({
                "status": "substituida",
                "reaberta_por_professor_id": professor_id,
                "motivo_reabertura": motivo,
            })
            .eq("id", tentativa_id)
            .execute()
        )
        if not upd.data:
            return _error("Não foi possível marcar a tentativa anterior como substituída.", 500)

        # 2) Cria a tentativa nova, pronta para o aluno iniciar (sem
        #    expires_at ainda — só é calculado quando o aluno de fato
        #    iniciar, via POST .../iniciar, igual a qualquer outra)
        nova = (
            db.table("quiz_tentativa")
            .insert({
                "aluno_id": tentativa["aluno_id"],
                "quiz_id": tentativa["quiz_id"],
                "numero_tentativa": tentativa["numero_tentativa"] + 1,
                "status": "em_andamento",
                "iniciado_em": datetime.now(timezone.utc).isoformat(),
                "reaberta_por_professor_id": professor_id,
                "motivo_reabertura": motivo,
            })
            .execute()
        )
        if not nova.data:
            return _error("A tentativa anterior foi substituída, mas a nova não pôde ser criada.", 500)

        _criar_notificacao(
            db,
            tentativa["aluno_id"],
            "Nova tentativa autorizada",
            f"O professor autorizou uma nova tentativa na prova \"{quiz.get('titulo', '')}\". "
            f"Motivo: {motivo}",
        )

        return _success({
            "message": "Nova tentativa autorizada. O aluno foi notificado e já pode iniciá-la.",
            "tentativa_substituida": upd.data[0],
            "tentativa_nova": nova.data[0],
        })

    except Exception:
        app.logger.exception("Erro ao autorizar nova tentativa.")
        return _error("Não foi possível autorizar a nova tentativa. Tente novamente.", 500)


if __name__ == "__main__":
    app.run(debug=True)