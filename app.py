"""Interface facultative : utiliser uniquement des images de recherche ISIC."""
import sys,tempfile
from pathlib import Path
import streamlit as st
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from multimodal import LocalVLM, MedicalAgent
from isic_tools import DISCLAIMER
st.title('Agent multimodal — ISIC 2017')
st.warning(DISCLAIMER+' Utiliser des images de recherche, pas des données de patients.')
@st.cache_resource
def get_agent():return MedicalAgent(ROOT,LocalVLM())
file=st.file_uploader('Image dermoscopique de recherche',type=['png','jpg','jpeg'])
question=st.text_input('Question','Décris les caractéristiques visuelles de cette lésion.')
if file is not None:
    st.image(file,caption='Image fournie',width=350)
    if st.button('Analyser'):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/('image'+Path(file.name).suffix); p.write_bytes(file.getvalue())
            result=get_agent()(p,question)
        st.write(result['answer']); st.caption(DISCLAIMER)
        st.write('Outils sélectionnés :',result['tools']); st.json(result.get('evidence',{}))
        if result.get('errors'):st.warning(str(result['errors']))
