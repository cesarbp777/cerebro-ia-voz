import streamlit as st
import numpy as np
import random
import edge_tts
import asyncio
import wikipedia
import requests

st.set_page_config(page_title="Cerebro IA", page_icon="🧠")
st.title("🧠 Cerebro Artificial Híbrido con Voz")

def sigmoide(x): return 1 / (1 + np.exp(-x))
def derivada_sigmoide(x): return x * (1 - x)
def limpiar(f): return "".join(c for c in f.lower() if c not in "?¿!¡,.").split()
def a_numeros(f, v): return np.array([1 if p in limpiar(f) else 0 for p in v])

if "ok" not in st.session_state:
    st.session_state.vocab = ["hola", "buenos", "dias", "quien", "eres", "como", "estas", "genial", "inteligente", "bien", "gracias", "amigo", "tonto", "malo", "aburrido", "odio", "inutil", "perdon", "adios", "salir", "chiste", "broma", "reir", "donde", "vives", "ubicacion", "ciudad"]
    st.session_state.datos = [
        ("hola", [1,0,0,0,0,0,0]), ("buenos dias", [1,0,0,0,0,0,0]),
        ("quien eres", [0,1,0,0,0,0,0]), ("como estas", [0,1,0,0,0,0,0]),
        ("eres genial inteligente", [0,0,1,0,0,0,0]), ("gracias amigo perdon", [0,0,1,0,0,0,0]),
        ("eres tonto malo aburrido", [0,0,0,1,0,0,0]), ("te odio inutil", [0,0,0,1,0,0,0]),
        ("adios salir", [0,0,0,0,1,0,0]), ("cuentame un chiste broma reir", [0,0,0,0,0,1,0]),
        ("donde estas vives ubicacion ciudad", [0,0,0,0,0,0,1])
    ]
    st.session_state.animo = 0
    st.session_state.chat = []
    st.session_state.ok = True

if "p1" not in st.session_state:
    np.random.seed(42)
    X = np.array([a_numeros(f, st.session_state.vocab) for f, _ in st.session_state.datos])
    Y = np.array([i for _, i in st.session_state.datos])
    p1 = 2 * np.random.random((len(st.session_state.vocab), 14)) - 1
    p2 = 2 * np.random.random((14, 7)) - 1
    for _ in range(4000):
        h = sigmoide(np.dot(X, p1))
        o = sigmoide(np.dot(h, p2))
        d2 = (Y - o) * derivada_sigmoide(o)
        d1 = d2.dot(p2.T) * derivada_sigmoide(h)
        p2 += h.T.dot(d2) * 0.5
        p1 += X.T.dot(d1) * 0.5
    st.session_state.p1, st.session_state.p2 = p1, p2

with st.sidebar:
    st.header("⚙️ Identidad")
    ia = st.text_input("Nombre IA:", "Code")
    gen = st.selectbox("Género:", ["Masculino", "Femenino", "Neutro"])
    voz = st.text_input("Voz:", "es-EC-LuisNeural")
    usr = st.text_input("Tu nombre:", "César")
    ciu = st.text_input("Ciudad:", "Santiago, Chile")
    sonido = st.checkbox("🔊 Voz", True)
    st.metric("Ánimo", f"{st.session_state.animo} / 100")

oa = "a" if gen == "Femenino" else ("o" if gen == "Masculino" else "e")

def buscar_web(preg):
    p = preg.lower()
    if any(k in p for k in ["temperatura", "clima", "tiempo", "grados", "calor", "frio"]):
        try:
            c = ciu.split(",")[0].strip()
            g = requests.get(f"https://open-meteo.com{c}&count=1&language=es").json()["results"][0]
            w = requests.get(f"https://open-meteo.com{g['latitude']}&longitude={g['longitude']}&current_weather=true").json()["current_weather"]
            return f"En {g['name']} hay {w['temperature']} grados Celsius con vientos de {w['windspeed']} kilómetros por hora, {usr}."
        except Exception:
            pass
    try:
        wikipedia.set_lang("es")
        tema = p.replace("que es", "").replace("quien fue", "").replace("?", "").replace("¿", "").strip()
        res = wikipedia.search(tema)
        if res: return f"Según Wikipedia, {usr}: {wikipedia.summary(res[0], sentences=2)}"
    except Exception:
        pass
    return f"No encontré datos exactos sobre eso en español, {usr}."

async def _tts(txt, v):
    com = edge_tts.Communicate(txt, v)
    data = b""
    async for ch in com.stream():
        if ch["type"] == "audio": data += ch["data"]
    return data

for m in st.session_state.chat:
    with st.chat_message(m["r"]): st.write(m["t"])

msg = st.chat_input(f"Habla con {ia}...")
if msg:
    st.session_state.chat.append({"r": "user", "t": msg})
    with st.chat_message("user"): st.write(msg)
    vec = a_numeros(msg, st.session_state.vocab)
    if np.sum(vec) == 0 or len(limpiar(msg)) > 3:
        emo = "INVESTIGANDO"
        with st.spinner("Buscando..."): resp = buscar_web(msg)
    else:
        idx = np.argmax(sigmoide(np.dot(sigmoide(np.dot(vec, st.session_state.p1)), st.session_state.p2)))
        if idx == 2: st.session_state.animo = min(100, st.session_state.animo + 40)
        elif idx == 3: st.session_state.animo = max(-100, st.session_state.animo - 50)
        elif idx == 0: st.session_state.animo = min(100, st.session_state.animo + 10)
        a = st.session_state.animo
        emo = "FELIZ" if a >= 30 else ("ENOJADO" if a <= -30 else "NEUTRAL")
        frases = {
            0: f"¡Hola {usr}! Estoy list{oa} para conversar.",
            1: f"Soy {ia}, tu inteligencia artificial creada en Python.",
            2: f"¡Muchas gracias {usr}! Me subes el ánimo.",
            3: f"Eso no fue amable {usr}, me estoy molestando.",
            4: f"¡Hasta luego {usr}! Nos vemos pronto.",
            5: "¿Qué le dice un bit al otro? Nos vemos en el bus.",
            6: f"Estoy en Streamlit conectado contigo en {ciu}."
        }
        resp = frases[idx]
    final = f"**{ia} [{emo}]:** {resp}"
    st.session_state.chat.append({"r": "assistant", "t": final})
    with st.chat_message("assistant"):
        st.write(final)
        if sonido: st.audio(asyncio.run(_tts(resp, voz)), format="audio/mp3", autoplay=True)
