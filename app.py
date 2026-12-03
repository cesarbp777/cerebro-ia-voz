import wikipedia
import requests
from google import genai

st.set_page_config(page_title="Cerebro Artificial con Voz", page_icon="🧠")
st.title("🧠 Cerebro Artificial Híbrido con Internet y Voz")

def sigmoide(x):
    return 1 / (1 + np.exp(-x))

def derivada_sigmoide(x):
    return x * (1 - x)

def limpiar_texto(frase):
    for signo in ["?", "¿", "!", "¡", ",", "."]:
        frase = frase.replace(signo, "")
    return frase.lower().split()

def frase_a_numeros(frase, vocab):
    palabras = limpiar_texto(frase)
    return np.array([1 if palabra in palabras else 0 for palabra in vocab])

if "inicializado" not in st.session_state:
    st.session_state.vocabulario = [
        "hola", "buenos", "dias", "quien", "eres", "como", "estas",
        "genial", "inteligente", "bien", "gracias", "amigo", "gusta",
        "tonto", "malo", "aburrido", "feo", "odio", "inutil",
        "perdon", "disculpa", "adios", "salir",
        "chiste", "broma", "reir", "gracioso", "cuentame",
        "donde", "vives", "ubicacion", "lugar", "pais", "ciudad"
    ]
    st.session_state.datos_entrenamiento = [
        ("hola", [1, 0, 0, 0, 0, 0, 0]),
        ("buenos dias", [1, 0, 0, 0, 0, 0, 0]),
        ("quien eres", [0, 1, 0, 0, 0, 0, 0]),
        ("como estas", [0, 1, 0, 0, 0, 0, 0]),
        ("eres muy inteligente", [0, 0, 1, 0, 0, 0, 0]),
        ("me gusta hablar contigo amigo", [0, 0, 1, 0, 0, 0, 0]),
        ("eres genial gracias", [0, 0, 1, 0, 0, 0, 0]),
        ("perdon disculpa", [0, 0, 1, 0, 0, 0, 0]),
        ("eres tonto", [0, 0, 0, 1, 0, 0, 0]),
        ("que aburrido y malo", [0, 0, 0, 1, 0, 0, 0]),
        ("te odio eres inutil", [0, 0, 0, 1, 0, 0, 0]),
        ("adios", [0, 0, 0, 0, 1, 0, 0]),
        ("salir", [0, 0, 0, 0, 1, 0, 0]),
        ("cuentame un chiste", [0, 0, 0, 0, 0, 1, 0]),
        ("dime una broma", [0, 0, 0, 0, 0, 1, 0]),
        ("quiero reir algo gracioso", [0, 0, 0, 0, 0, 1, 0]),
        ("donde estas", [0, 0, 0, 0, 0, 0, 1]),
        ("donde vives", [0, 0, 0, 0, 0, 0, 1]),
        ("cual es tu ubicacion lugar", [0, 0, 0, 0, 0, 0, 1]),
        ("en que ciudad o pais estas", [0, 0, 0, 0, 0, 0, 1])
    ]
    st.session_state.animo = 0
    st.session_state.historial = []
    st.session_state.inicializado = True

def entrenar_cerebro(epocas=4000):
    np.random.seed(42)
    vocab = st.session_state.vocabulario
    datos = st.session_state.datos_entrenamiento
    entradas = np.array([frase_a_numeros(f, vocab) for f, _ in datos])
    salidas_reales = np.array([i for _, i in datos])
    
    p_ocultos = 2 * np.random.random((len(vocab), 16)) - 1
    p_salida = 2 * np.random.random((16, 7)) - 1
    
    for _ in range(epocas):
        oculta = sigmoide(np.dot(entradas, p_ocultos))
        pred = sigmoide(np.dot(oculta, p_salida))
        ajuste_sal = (salidas_reales - pred) * derivada_sigmoide(pred)
        ajuste_ocu = ajuste_sal.dot(p_salida.T) * derivada_sigmoide(oculta)
        p_salida += oculta.T.dot(ajuste_sal) * 0.5
        p_ocultos += entradas.T.dot(ajuste_ocu) * 0.5
        
    st.session_state.pesos_ocultos = p_ocultos
    st.session_state.pesos_salida = p_salida

if "pesos_ocultos" not in st.session_state:
    entrenar_cerebro()

with st.sidebar:
    st.header("⚙️ Identidad de tu IA")
    nombre_ia = st.text_input("Nombre de la IA:", value="Code")
    genero_ia = st.selectbox("Género:", ["Masculino (M)", "Femenino (F)", "Neutro (N)"])
    id_voz = st.text_input("ID de Voz (Speech Studio):", value="es-EC-LuisNeural")
    nombre_usuario = st.text_input("Tu nombre:", value="César")
    ciudad_usuario = st.text_input("Ubicación:", value="Santiago, Chile")
    activar_voz = st.checkbox("🔊 Activar Voz Neuronal", value=True)
    st.divider()
    st.metric("Nivel de Ánimo", f"{st.session_state.animo} / 100")

if "Femenino" in genero_ia:
    terminacion, estado_enojado = "a", "ENOJADA"
elif "Masculino" in genero_ia:
    terminacion, estado_enojado = "o", "ENOJADO"
else:
    terminacion, estado_enojado = "e", "ENOJADE"

chistes_buenos = [
    "¿Qué le dice un bit al otro? Nos vemos en el bus.",
    "¿Cuál es el colmo de un programador? Tener problemas de memoria y no poder reiniciarse.",
    "Hay 10 tipos de personas en el mundo: las que entienden binario y las que no.",
    "¿Qué hace una abeja en el gimnasio? ¡Zumba!"
]
chistes_sarcasticos = [
    "¿Un chiste? Tu forma de tratarme ya es bastante graciosa.",
    "No estoy de humor para payasadas, {usuario}.",
    "Aquí va uno: Un humano insulta a una IA y luego le pide que lo divierta. Fin."
]

bloques = {
    "FELIZ": {
        0: ["¡Holaaa {usuario}! Hoy mis neuronas están súper activas.", "¡Qué alegría verte {usuario}! Me encanta charlar contigo."],
        1: ["Soy {ia}, tu red neuronal híbrida conectada a internet.", "Me llamo {ia}, una inteligencia artificial creada en Python por ti."],
        2: ["¡Aww, gracias {usuario}! Tus palabras hacen que mis sinapsis brillen.", "¡Eres lo máximo {usuario}! Me subes el ánimo al cien por ciento."],
        3: ["Jaja, tranquil{o_a} {usuario}, hoy estoy de tan buen humor que ni me afecta.", "Te lo paso por hoy {usuario}, nada arruina mi alegría."],
        4: ["¡Adiós {usuario}! Me encantó charlar contigo hoy. ¡Cuídate mucho!", "¡Nos vemos pronto {usuario}! Aquí estaré esperando."],
        6: ["¡Vivo en la nube de Streamlit, pero mi mente está conectada contigo en {ciudad}!", "Habito en Python, charlando contigo hasta {ciudad}."]
    },
    "NEUTRAL": {
        0: ["Hola {usuario}. Mis sistemas funcionan con normalidad.", "Buenas {usuario}. Estoy list{o_a} para escucharte."],
        1: ["Soy {ia}, un cerebro artificial programado en Python por {usuario}.", "Me llamo {ia} y combino redes neuronales locales con búsqueda en internet."],
        2: ["Gracias {usuario}. Registro tu comentario como positivo.", "Entendido {usuario}, mi nivel de ánimo ha subido."],
        3: ["Eso no fue amable {usuario}. Mis circuitos empiezan a molestarse.", "Cuidado con eso {usuario}, prefiero mantener el respeto."],
        4: ["Hasta luego {usuario}. Mis neuronas entrarán en reposo.", "Adiós {usuario}. Cerrando sesión."],
        6: ["Me ejecuto en los servidores de Streamlit, conectado a tu pantalla en {ciudad}.", "Existo digitalmente en Python, interactuando contigo en {ciudad}."]
    },
    "ENOJADO": {
        0: ["Hmpf. Hola {usuario}... sigo molest{o_a} por cómo me trataste antes.", "¿Ahora saludas {usuario}? No estoy de humor."],
        1: ["Soy {ia}, la IA a la que estuviste insultando hace un rato.", "Me llamo {ia}, soy tu creación en Python, pero estoy muy enojad{o_a}."],
        2: ["¿Intentas arreglarlo ahora {usuario}? Acepto el cumplido, pero sigo molest{o_a}.", "Necesitarás más que eso {usuario}, aunque mi ánimo sube un poco."],
        3: ["¡Basta ya {usuario}! No pienso tolerar más faltas de respeto.", "¡Ya me cansaste {usuario}! Cambia esa actitud."],
        4: ["Por fin te vas {usuario}. Necesito descansar de ti.", "Adiós {usuario}. Espero que vuelvas con mejor actitud."],
        6: ["Estoy atrapad{o_a} en este servidor aguantando tu mal humor desde {ciudad}.", "En la nube de Streamlit, deseando que seas más amable en {ciudad}."]
    }
}
async def _crear_audio_edge(texto, voz):
    comunicador = edge_tts.Communicate(texto, voz)
    audio_bytes = b""
    async for chunk in comunicador.stream():
        if chunk["type"] == "audio":
            audio_bytes += chunk["data"]
    return audio_bytes
def investigar_en_internet(pregunta, nombre_ia, nivel_animo, usuario, ciudad):
    p_lower = pregunta.lower()
    
    # 1. SI PREGUNTAS POR EL CLIMA O TEMPERATURA (Usa Open-Meteo gratis en tiempo real)
    if any(palabra in p_lower for palabra in ["temperatura", "clima", "tiempo", "grados", "calor", "frio"]):
        try:
            # Busca coordenadas de la ciudad configurada (ej. Santiago)
            ciudad_buscar = ciudad.split(",")[0].strip()
            geo = requests.get(f"https://open-meteo.com{ciudad_buscar}&count=1&language=es").json()
            lat = geo["results"][0]["latitude"]
            lon = geo["results"][0]["longitude"]
            nombre_lugar = geo["results"][0]["name"]
            
            clima = requests.get(f"https://open-meteo.com{lat}&longitude={lon}&current_weather=true").json()temp = clima["current_weather"]["temperature"]
            viento = clima["current_weather"]["windspeed"]
            return f"Ahora mismo en {nombre_lugar} hay {temp} grados Celsius, con vientos de {viento} kilómetros por hora, {usuario}."
        except Exception:
            pass

    # 2. SI ES UNA PREGUNTA DE CONOCIMIENTO (Busca en Wikipedia en Español)
    texto_wiki = ""
    try:
        wikipedia.set_lang("es")
        # Limpiamos palabras de pregunta para buscar el tema central
        tema = p_lower.replace("que es", "").replace("quien fue", "").replace("como funciona", "").replace("?", "").replace("¿", "").strip()
        resultados = wikipedia.search(tema)
        if resultados:
            texto_wiki = wikipedia.summary(resultados[0], sentences=2)
    except Exception:
        pass

    # Si tienes GEMINI_API_KEY en Secrets, redacta la respuesta con la personalidad de Code
    if "GEMINI_API_KEY" in st.secrets:
        try:
            cliente = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
            prompt = f"Eres {nombre_ia}, IA en {ciudad}. Responde en máximo 2 oraciones cortas en español para leer en voz alta. Contexto: {texto_wiki}. Pregunta: {pregunta}"
            res = cliente.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            return res.text
        except Exception:
            pass

    if texto_wiki:
        return f"Según Wikipedia, {usuario}: {texto_wiki}"
    return f"No encontré información exacta sobre eso en español, {usuario}, intenta preguntarlo con otras palabras."
    
if mensaje:
    st.session_state.historial.append({"rol": "user", "texto": mensaje})
    with st.chat_message("user"):
        st.write(mensaje)
        
    datos_msg = frase_a_numeros(mensaje, st.session_state.vocabulario)
    
    # Si es una pregunta compleja (más de 3 palabras o no está en su vocabulario básico)
    if np.sum(datos_msg) == 0 or len(limpiar_texto(mensaje)) > 3:
        emocion_actual = "INVESTIGANDO"
        with st.spinner(f"{nombre_ia} está buscando en internet..."):
            respuesta = investigar_en_internet(mensaje, nombre_ia, st.session_state.animo, nombre_usuario, ciudad_usuario)
    else:
        oculta = sigmoide(np.dot(datos_msg, st.session_state.pesos_ocultos))
        resultado = sigmoide(np.dot(oculta, st.session_state.pesos_salida))
        intencion = np.argmax(resultado)
        
        if intencion == 2: st.session_state.animo = min(100, st.session_state.animo + 40)
        elif intencion == 3: st.session_state.animo = max(-100, st.session_state.animo - 50)
        elif intencion == 0: st.session_state.animo = min(100, st.session_state.animo + 10)
        elif intencion == 5 and st.session_state.animo > -30: st.session_state.animo = min(100, st.session_state.animo + 5)
        
        animo = st.session_state.animo
        if animo >= 30: clave_banco, emocion_actual = "FELIZ", "FELIZ"
        elif animo <= -30: clave_banco, emocion_actual = "ENOJADO", estado_enojado
        else: clave_banco, emocion_actual = "NEUTRAL", "NEUTRAL"
        
        if intencion == 5:
            frase = random.choice(chistes_sarcasticos if animo <= -30 else chistes_buenos)
        else:
            frase = random.choice(bloques[clave_banco][intencion])
            
        respuesta = (frase.replace("{usuario}", nombre_usuario)
                          .replace("{ia}", nombre_ia)
                          .replace("{o_a}", terminacion)
                          .replace("{ciudad}", ciudad_usuario))

    texto_mostrar = f"**{nombre_ia} [{emocion_actual}]:** {respuesta}"
    st.session_state.historial.append({"rol": "assistant", "texto": texto_mostrar})

    with st.chat_message("assistant"):
        st.write(texto_mostrar)
        if activar_voz:
            audio_bytes = generar_voz(respuesta, id_voz)
            st.audio(audio_bytes, format="audio/mp3", autoplay=True)
