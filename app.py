import os
import tempfile
import nltk
import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def setup_nltk():
    nltk_dir = tempfile.mkdtemp(prefix="nltk_data_")
    os.chmod(nltk_dir, 0o700)
    for package in ("punkt_tab", "averaged_perceptron_tagger_eng"):
        if not nltk.download(package, download_dir=nltk_dir, quiet=True, force=True):
            raise RuntimeError(f"Could not download NLTK resource: {package}")
    for root, dirs, files in os.walk(nltk_dir):
        os.chmod(root, 0o700)
        for file in files:
            os.chmod(os.path.join(root, file), 0o600)
    return nltk_dir

NLTK_DIR = setup_nltk()
os.environ["NLTK_DATA"] = NLTK_DIR
nltk.data.path = [NLTK_DIR]
nltk.data.find("tokenizers/punkt_tab/english/")
nltk.data.find("taggers/averaged_perceptron_tagger_eng/")

from new2 import MiniRecombiner

MODEL_PATH = os.path.join(APP_DIR, "Barthes.txt")

st.title("Mini Recombiner")
st.caption("Click Generate to produce short recombined sentences from Barthes' essay")


n_sent = st.slider("Sentences per click", 1, 10, 5)
if "model" not in st.session_state:
    with st.spinner("Loading model (first run may take a few seconds)..."):
        st.session_state.model = MiniRecombiner(MODEL_PATH)

if st.button("Generate"):
    with st.spinner("Generating..."):
        out = []
        for _ in range(n_sent):
            s = st.session_state.model.generate_sentence()
            if s:
                out.append(s)
    if out:
        st.text_area("Output", value="\n".join(out), height=200)
    else:
        st.info("No sentence generated. Try again.")