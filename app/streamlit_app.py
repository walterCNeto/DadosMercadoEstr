"""App de acompanhamento DadosMercadoEstr. Entrada: `streamlit run app/streamlit_app.py`."""

import streamlit as st

st.set_page_config(page_title="DadosMercadoEstr", page_icon=":material/analytics:", layout="wide")

paginas = [
    st.Page("pages/painel.py", title="Painel", icon=":material/dashboard:", default=True),
    st.Page("pages/serie.py", title="Série", icon=":material/show_chart:"),
    st.Page("pages/focus.py", title="Focus", icon=":material/track_changes:"),
    st.Page("pages/cenarios.py", title="Cenários", icon=":material/science:"),
    st.Page("pages/qualidade.py", title="Qualidade", icon=":material/fact_check:"),
]
st.navigation(paginas).run()
