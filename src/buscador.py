"""Búsqueda semántica sobre el corpus de gobierno de datos (DAMA-DMBOK y fuentes relacionadas).

Es la herramienta que usan los agentes. Es independiente de la Tarea 2:
- El corpus ya fragmentado está en corpus/fragmentos.jsonl (1.703 fragmentos).
- Los embeddings se calculan con bge-m3 en Ollama (local, sin costo) y se guardan en
  indice/embeddings_bge-m3.npy la primera vez; después solo se cargan.
- La búsqueda es exacta por similitud coseno con NumPy. Con menos de 2.000 fragmentos
  da el mismo resultado que una base vectorial y evita los problemas de Chroma con
  rutas que tienen tildes o están en Google Drive.

Uso rápido desde la terminal (con Ollama abierto):
    python src/buscador.py "¿Qué roles define DAMA para el gobierno de datos?"
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests

RAIZ = Path(__file__).resolve().parent.parent
FRAGMENTOS = RAIZ / "corpus" / "fragmentos.jsonl"
CARPETA_INDICE = RAIZ / "indice"

OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = "http://" + OLLAMA_URL
MODELO_EMBED = os.getenv("MODELO_EMBED", "bge-m3")

TIPO_FUENTE = {
    "A": "DAMA-DMBOK2",
    "B": "Guía colombiana (MinTIC/DANE)",
    "C": "Normativa colombiana",
    "D": "Referente de otra institución",
    "F": "Documento de la Universidad Icesi",
}


class ErrorBuscador(RuntimeError):
    pass


_SESION = requests.Session()


def _normalizar(m: np.ndarray) -> np.ndarray:
    return m / np.linalg.norm(m, axis=1, keepdims=True).clip(min=1e-12)


def _embed_lote(textos: list[str], reintentos: int = 6) -> list:
    """Un lote con reintentos. En Windows, Ollama puede agotar temporalmente las conexiones
    internas ("espacio de búfer") si recibe muchas solicitudes seguidas: se espera y se reintenta."""
    for intento in range(reintentos + 1):
        try:
            r = _SESION.post(f"{OLLAMA_URL}/api/embed",
                             json={"model": MODELO_EMBED, "input": textos}, timeout=600)
        except requests.ConnectionError as e:
            if intento == reintentos:
                raise ErrorBuscador(f"No hay conexión con Ollama en {OLLAMA_URL}. Abre Ollama o ejecuta `ollama serve`.") from e
        else:
            if r.status_code == 200:
                return r.json()["embeddings"]
            if r.status_code == 404 or "not found" in r.text.lower():
                raise ErrorBuscador(f"Falta el modelo de embeddings. Ejecuta: ollama pull {MODELO_EMBED}")
            if intento == reintentos:
                raise ErrorBuscador(f"Ollama respondió {r.status_code}: {r.text[:300]}")
        espera = 5 * (intento + 1)
        print(f"  Ollama ocupado; se reintenta en {espera} s (intento {intento + 1} de {reintentos})")
        time.sleep(espera)


def _embed(textos: list[str]) -> np.ndarray:
    return _normalizar(np.asarray(_embed_lote(textos), dtype=np.float32))


def verificar_ollama() -> str:
    """Devuelve un mensaje de estado o lanza ErrorBuscador."""
    for intento in range(4):            # Ollama puede tardar en responder justo después de abrirlo
        try:
            r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=30)
            r.raise_for_status()
            break
        except requests.RequestException as e:
            if intento == 3:
                raise ErrorBuscador(f"Ollama no responde en {OLLAMA_URL}. Ciérralo por completo y ábrelo de nuevo "
                                    "(o ejecuta `ollama serve`).") from e
            print(f"Ollama no responde todavía; se reintenta en 10 s (intento {intento + 1} de 3)")
            time.sleep(10)
    nombres = {m["name"] for m in r.json().get("models", [])}
    if not ({MODELO_EMBED, f"{MODELO_EMBED}:latest"} & nombres):
        raise ErrorBuscador(f"Falta el modelo de embeddings. Ejecuta: ollama pull {MODELO_EMBED}")
    return f"Ollama OK en {OLLAMA_URL} con {MODELO_EMBED}"


class Buscador:
    def __init__(self, ruta_fragmentos: Path = FRAGMENTOS, carpeta_indice: Path = CARPETA_INDICE):
        self.fragmentos = [json.loads(l) for l in open(ruta_fragmentos, encoding="utf-8")]
        self.capas = np.array([f["metadatos"]["capa"] for f in self.fragmentos])
        self.ruta_indice = Path(carpeta_indice) / f"embeddings_{MODELO_EMBED.replace(':', '_')}.npy"
        self.matriz = self._cargar_o_construir()

    def _cargar_o_construir(self) -> np.ndarray:
        if self.ruta_indice.exists():
            m = np.load(self.ruta_indice)
            if m.shape[0] == len(self.fragmentos):
                return m
            print("El índice no coincide con el corpus; se reconstruye.")
        return self._construir()

    def _construir(self, lote: int = 8, pausa_s: float = 0.3) -> np.ndarray:
        """Calcula los embeddings por lotes pequeños, con pausas, y guarda el avance cada
        10 lotes en un archivo parcial. Si se interrumpe, al volver a correr continúa donde iba."""
        textos = [f["documento"] for f in self.fragmentos]
        self.ruta_indice.parent.mkdir(parents=True, exist_ok=True)
        parcial = self.ruta_indice.with_suffix(".parcial.npy")
        vectores = list(np.load(parcial)) if parcial.exists() else []
        if vectores:
            print(f"Se retoma el cálculo: {len(vectores)} de {len(textos)} fragmentos ya calculados.")
        else:
            print(f"Calculando embeddings de {len(textos)} fragmentos con {MODELO_EMBED} "
                  "(solo la primera vez; tarda unos minutos)...")
        for n, i in enumerate(range(len(vectores), len(textos), lote), start=1):
            vectores.extend(_embed_lote(textos[i:i + lote]))
            if n % 10 == 0:
                np.save(parcial, np.asarray(vectores, dtype=np.float32))
                print(f"  {len(vectores)}/{len(textos)} fragmentos")
            time.sleep(pausa_s)
        m = _normalizar(np.asarray(vectores, dtype=np.float32))
        np.save(self.ruta_indice, m)
        if parcial.exists():
            try:
                parcial.unlink()
            except OSError:
                pass
        print(f"Índice guardado en {self.ruta_indice}")
        return m

    @staticmethod
    def cita(meta: dict) -> str:
        return f"{meta['id_doc']}, p. {meta['pagina']}" if meta.get("pagina") else meta["id_doc"]

    def buscar(self, consulta: str, k: int = 5, min_dama: int = 1, max_caracteres: int = 900) -> list[dict]:
        """Los k fragmentos más parecidos a la consulta, con al menos `min_dama` de la capa A (DAMA)."""
        q = _embed([consulta])[0]
        sim = self.matriz @ q
        orden = np.argsort(-sim)
        elegidos = list(orden[:k])
        n_dama = int((self.capas[elegidos] == "A").sum())
        if n_dama < min_dama:
            extra = [i for i in orden[k:] if self.capas[i] == "A"][:min_dama - n_dama]
            no_dama = [i for i in elegidos if self.capas[i] != "A"]
            for quitar, poner in zip(reversed(no_dama), extra):   # se cambian los no-DAMA menos parecidos
                elegidos[elegidos.index(quitar)] = poner
            elegidos.sort(key=lambda i: -sim[i])
        salida = []
        for i in elegidos:
            f = self.fragmentos[i]
            m = f["metadatos"]
            salida.append({
                "id": f["id"],
                "cita": self.cita(m),
                "tipo_fuente": TIPO_FUENTE.get(m["capa"], "Otra fuente"),
                "similitud": round(float(sim[i]), 3),
                "texto": f["documento"][:max_caracteres],
            })
        return salida


if __name__ == "__main__":
    pregunta = " ".join(sys.argv[1:]) or "¿Qué roles define DAMA para el gobierno de datos?"
    print(verificar_ollama())
    for r in Buscador().buscar(pregunta):
        print(f"[{r['cita']}] {r['tipo_fuente']} · sim {r['similitud']}\n   {r['texto'][:140]!r}")
