
import os
import re
import csv
import time
import logging
from pathlib import Path
from urllib.parse import urlparse, urljoin, unquote
from html.parser import HTMLParser

import requests
import cloudscraper
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

OPENALEX_URL = "https://api.openalex.org/works"

BUSQUEDA = os.getenv("OPENALEX_SEARCH", "cybersecurity")
OBJETIVO = 20
PER_PAGE = 100

CARPETA = Path("pdfs_descargados")
CARPETA.mkdir(parents=True, exist_ok=True)

CSV_RESULTADOS = "resultados_descargas.csv"
LOG_ARCHIVO = "descargas.log"

TIMEOUT = (10, 60)       # conexión, lectura
MIN_BYTES = 1024
DELAY_PAPER = 1.0        # pausa entre artículos
DELAY_REQUEST = 0.5      # pausa entre solicitudes realizadas por el script
MAX_URLS_POR_PAPER = 8   # evita seguir cadenas de enlaces indefinidas

API_KEY = os.getenv("OPENALEX_API_KEY", "")
MAILTO = os.getenv("OPENALEX_MAILTO", "")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "application/pdf,text/html,application/xhtml+xml,"
        "*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9,es;q=0.8",
}


# ============================================================
# 2. LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_ARCHIVO, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger("paper_downloader")


# ============================================================
# 3. SESIONES HTTP CON REINTENTOS
# ============================================================

def crear_sesion():
    sesion = requests.Session()

    retry = Retry(
        total=3,
        connect=3,
        read=2,
        status=3,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET", "HEAD"]),
        respect_retry_after_header=True,
    )

    adapter = HTTPAdapter(max_retries=retry)
    sesion.mount("https://", adapter)
    sesion.mount("http://", adapter)
    sesion.headers.update(HEADERS)

    return sesion


session = crear_sesion()

cscraper = cloudscraper.create_scraper(
    browser={
        "browser": "chrome",
        "platform": "windows",
        "mobile": False,
    }
)
cscraper.headers.update(HEADERS)


# ============================================================
# 4. EXTRACCIÓN DE ENLACES DESDE HTML
# ============================================================

class ExtractorEnlaces(HTMLParser):
    """Extrae enlaces y metadatos que pueden apuntar a PDF."""

    def __init__(self):
        super().__init__()
        self.enlaces = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)

        if tag == "a" and attrs.get("href"):
            href = attrs["href"]
            texto = attrs.get("type", "")
            self.enlaces.append((href, texto))

        # Metadatos utilizados frecuentemente por editoriales.
        if tag == "meta":
            nombre = (
                attrs.get("name")
                or attrs.get("property")
                or ""
            ).lower()

            if nombre in {
                "citation_pdf_url",
                "eprints.document_url",
                "wkhealth_pdf_url",
            }:
                contenido = attrs.get("content")
                if contenido:
                    self.enlaces.append((contenido, "application/pdf"))


def extraer_urls_pdf(html, base_url):
    parser = ExtractorEnlaces()

    try:
        parser.feed(html)
    except Exception:
        return []

    candidatos = []

    for href, content_type in parser.enlaces:
        href = href.strip()

        if not href or href.startswith(
            ("javascript:", "mailto:", "data:", "#")
        ):
            continue

        url = urljoin(base_url, unquote(href))
        parsed = urlparse(url)

        if parsed.scheme not in ("http", "https"):
            continue

        path = parsed.path.lower()
        tipo = content_type.lower()

        # Priorizar enlaces identificados explícitamente como PDF.
        if (
            path.endswith(".pdf")
            or "application/pdf" in tipo
        ):
            candidatos.insert(0, url)

        # Algunas editoriales usan rutas de descarga sin .pdf.
        elif any(
            palabra in path
            for palabra in ("/pdf/", "/download", "/fulltext")
        ):
            candidatos.append(url)

    # Eliminar duplicados conservando el orden.
    return list(dict.fromkeys(candidatos))


# ============================================================
# 5. VALIDACIÓN Y NOMBRES DE ARCHIVO
# ============================================================

def es_pdf_valido(contenido):
    """
    Comprueba la firma real del PDF y su tamaño.
    No confía únicamente en Content-Type.
    """
    return (
        len(contenido) >= MIN_BYTES
        and contenido[:5] == b"%PDF-"
    )


def nombre_archivo_para_work(work, indice):
    doi = (work.get("doi") or "").strip()
    doi = re.sub(r"^https?://doi\.org/", "", doi, flags=re.I)

    titulo = work.get("title") or "paper"
    identificador = doi or titulo

    identificador = re.sub(
        r"[^A-Za-z0-9._-]+", "_", identificador
    ).strip("._-")[:110]

    if not identificador:
        identificador = f"paper_{indice}"

    # El prefijo evita colisiones entre títulos/DOI repetidos.
    return CARPETA / f"{indice:04d}_{identificador}.pdf"


def referer_para(url):
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}/"


# ============================================================
# 6. PETICIONES Y REGISTRO DE INTENTOS
# ============================================================

def solicitar(url, metodo, historial):
    """
    Ejecuta una solicitud, registra el resultado y devuelve
    la respuesta si la petición fue aceptada.
    """
    respuesta = None
    error = None

    try:
        cliente = session if metodo == "requests" else cscraper

        headers = {"Referer": referer_para(url)}

        respuesta = cliente.get(
            url,
            headers=headers,
            timeout=TIMEOUT,
            allow_redirects=True,
        )

        # Registrar la respuesta incluso si es un error HTTP.
        registro = {
            "url": url,
            "metodo": metodo,
            "http": respuesta.status_code,
            "content_type": respuesta.headers.get(
                "Content-Type", ""
            ),
            "bytes": len(respuesta.content),
            "resultado": "",
            "detalle": "",
        }

        historial.append(registro)

        respuesta.raise_for_status()

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

        # Evitar duplicar el registro si ya registramos la respuesta.
        if not historial or historial[-1].get("url") != url \
                or historial[-1].get("metodo") != metodo:
            historial.append({
                "url": url,
                "metodo": metodo,
                "http": getattr(
                    getattr(exc, "response", None),
                    "status_code", ""
                ),
                "content_type": "",
                "bytes": 0,
                "resultado": "ERROR",
                "detalle": error,
            })
        else:
            historial[-1]["resultado"] = "ERROR"
            historial[-1]["detalle"] = error

        logger.warning("%s | %s | %s", metodo, url, error)

    finally:
        time.sleep(DELAY_REQUEST)

    return respuesta


# ============================================================
# 7. DESCARGA CON FALLBACKS
# ============================================================


def descargarPDF(ruta_destino: str, url_descarga: str):
    """
    Orden:
      1. URL de descarga recibida.
      2. Enlaces PDF extraídos de las páginas HTML (si aplica).
      3. requests y cloudscraper para cada URL candidata.

    Parámetros
    ----------
    ruta_destino : str
        Ruta completa (carpeta + nombre de archivo), p. ej.
        "/data/pdfs/mi_articulo.pdf".
    url_descarga : str
        URL desde la que se intenta descargar el PDF.
    """
    historial = []

    if not url_descarga:
        return False, "sin URL de descarga", historial

    if urlparse(url_descarga).scheme not in ("http", "https"):
        return False, "URL inválida", historial

    ruta = Path(ruta_destino)
    # Aseguramos que la carpeta exista (opcional, quítalo si ya lo gestionas fuera).
    ruta.parent.mkdir(parents=True, exist_ok=True)

    pendientes = [url_descarga]
    visitadas = set()

    while pendientes and len(visitadas) < MAX_URLS_POR_PAPER:
        url = pendientes.pop(0)

        if url in visitadas:
            continue

        if urlparse(url).scheme not in ("http", "https"):
            continue

        visitadas.add(url)

        for metodo in ("requests", "cloudscraper"):
            respuesta = solicitar(url, metodo, historial)

            if respuesta is None:
                continue

            registro = historial[-1]

            if es_pdf_valido(respuesta.content):
                # Escritura atómica: no deja un PDF parcial.
                temporal = ruta.with_suffix(".pdf.part")

                try:
                    temporal.write_bytes(respuesta.content)
                    temporal.replace(ruta)

                    registro["resultado"] = "PDF_OK"
                    registro["detalle"] = str(ruta)

                    return (
                        True,
                        f"{ruta.name} "
                        f"({ruta.stat().st_size / 1024:.1f} KB) "
                        f"[{metodo}]",
                        historial,
                    )

                except OSError as exc:
                    temporal.unlink(missing_ok=True)
                    registro["resultado"] = "ERROR_GUARDADO"
                    registro["detalle"] = str(exc)
                    logger.exception("No se pudo guardar %s", ruta)

            # Si se recibió HTML, buscar enlaces PDF.
            content_type = respuesta.headers.get(
                "Content-Type", ""
            ).lower()

            if (
                "text/html" in content_type
                or respuesta.content[:100].lower().find(b"<html") >= 0
                or respuesta.content[:100].lower().find(b"<!doctype html") >= 0
            ):
                nuevas = extraer_urls_pdf(
                    respuesta.text,
                    respuesta.url,
                )

                for nueva in nuevas:
                    if nueva not in visitadas and nueva not in pendientes:
                        pendientes.append(nueva)

            # Marcar por qué no se obtuvo un PDF.
            if registro["resultado"] == "":
                registro["resultado"] = "NO_PDF"
                registro["detalle"] = (
                    "Respuesta recibida, pero no es un PDF válido"
                )

    resumen = (
        f"sin descarga válida; URLs probadas: {len(visitadas)}"
    )
    return False, resumen, historial

