import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Configuración de la página
st.set_page_config(
    page_title="Streamlit Big Five Classifier",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Clasificador Big Five y Radar de Personalidad")
st.write("Ingresa tus puntuaciones de los rasgos OCEAN para clasificar tu personalidad y compararte con famosos de tu cluster.")

# Función para cargar los recursos necesarios
@st.cache_resource
def cargar_modelo_y_datos():
    try:
        kmeans = joblib.load('kmeans_bigFive_model.joblib')
        scaler = joblib.load('scaler_bigFive.joblib')
        url = "https://raw.githubusercontent.com/gerrymay/fcaData/refs/heads/master/oceanbig5.csv"
        df_original = pd.read_csv(url)
        # Asignar los clusters actuales a partir del modelo cargado para consistencia
        features_scaled = scaler.transform(df_original[['op', 'co', 'ex', 'ag', 'ne']])
        df_original['cluster'] = kmeans.predict(features_scaled)
        return kmeans, scaler, df_original
    except Exception as e:
        st.error(f"Error al cargar recursos: {e}")
        return None, None, None

kmeans, scaler, df = cargar_modelo_y_datos()

if kmeans is not None and scaler is not None and df is not None:
    st.sidebar.header("Introduce tus Resultados (Rasgos OCEAN)")
    
    # Barras de control ajustadas a los límites descriptivos del dataset original
    op_user = st.sidebar.slider("Apertura Mental (op)", 0.0, 80.0, 45.0, 0.1)
    co_user = st.sidebar.slider("Conciencia / Orden (co)", 0.0, 60.0, 25.0, 0.1)
    ex_user = st.sidebar.slider("Extroversión (ex)", 0.0, 70.0, 40.0, 0.1)
    ag_user = st.sidebar.slider("Amabilidad (ag)", 0.0, 50.0, 25.0, 0.1)
    ne_user = st.sidebar.slider("Neuroticismo (ne)", 0.0, 70.0, 15.0, 0.1)

    # Crear DataFrame con los datos de entrada en el orden requerido
    user_df = pd.DataFrame([[op_user, co_user, ex_user, ag_user, ne_user]], columns=['op', 'co', 'ex', 'ag', 'ne'])
    
    # Predecir Cluster del Usuario
    user_scaled = scaler.transform(user_df)
    predicted_cluster = kmeans.predict(user_scaled)[0]
    
    # Mostrar el cluster asignado
    st.subheader(f"🎯 Tu Grupo Asignado: **Cluster {predicted_cluster}**")
    
    # Obtener Famosos de este cluster (head 5)
    famosos_cluster = df[df['cluster'] == predicted_cluster].head(5)
    
    st.write("### 🌟 Famosos en este mismo cluster:")
    st.dataframe(famosos_cluster[['usuario', 'op', 'co', 'ex', 'ag', 'ne']])
    
    # Calcular los promedios del cluster asignado para el radar
    cluster_avg = df[df['cluster'] == predicted_cluster][['op', 'co', 'ex', 'ag', 'ne']].mean().values
    user_vals = [op_user, co_user, ex_user, ag_user, ne_user]
    
    # Gráfico de Radar
    labels = ['Apertura (op)', 'Conciencia (co)', 'Extroversión (ex)', 'Amabilidad (ag)', 'Neuroticismo (ne)']
    num_vars = len(labels)
    
    # Cerrar los vectores para que la gráfica de radar se complete en círculo
    cluster_radar = np.concatenate((cluster_avg, [cluster_avg[0]]))
    user_radar = np.concatenate((user_vals, [user_vals[0]]))
    
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]
    
    # Crear figura radial
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    
    # Trazar el promedio del Cluster
    ax.plot(angles, cluster_radar, color='#1f77b4', linewidth=2, label=f'Promedio Cluster {predicted_cluster}')
    ax.fill(angles, cluster_radar, color='#1f77b4', alpha=0.25)
    
    # Trazar los resultados del usuario
    ax.plot(angles, user_radar, color='#d62728', linewidth=2, linestyle='--', label='Mis Resultados')
    ax.fill(angles, user_radar, color='#d62728', alpha=0.15)
    
    # Ajustes visuales de orientación
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    
    plt.xticks(angles[:-1], labels, fontsize=10, weight='bold')
    ax.set_rlabel_position(0)
    
    # Escala dinámica según los valores máximos
    max_limit = max(max(user_vals), max(cluster_avg)) + 10
    plt.ylim(0, max_limit)
    
    plt.legend(loc='upper right', bbox_to_anchor=(1.2, 1.15))
    plt.title(f'Comparación: Mi Perfil vs. Promedio Cluster {predicted_cluster}', size=12, weight='bold', y=1.1)
    
    st.pyplot(fig)
else:
    st.info("Por favor, asegúrate de haber guardado y cargado correctamente los archivos del modelo en tu entorno de ejecución.")
