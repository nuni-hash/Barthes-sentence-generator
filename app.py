import os
import shutil
import nltk
import streamlit as st



APP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_NLTK = os.path.join(APP_DIR, "nltk_data")
NLTK_DIR = os.environ.get("NLTK_DATA_PATH") or os.path.join(os.path.expanduser("~"), "nltk_data")
os.environ["NLTK_DATA"] = NLTK_DIR
os.makedirs(NLTK_DIR, mode=0o700, exist_ok=True)
os.chmod(NLTK_DIR, 0o700)
other_nltk_paths = [path for path in nltk.data.path if path not in (REPO_NLTK, NLTK_DIR)]
nltk.data.path = [NLTK_DIR, *other_nltk_paths]



for resource, package, bundled_path in (
    ("tokenizers/punkt_tab/english/", "punkt_tab", "tokenizers/punkt_tab"),
    (
        "taggers/averaged_perceptron_tagger_eng/",
        "averaged_perceptron_tagger_eng",
        "taggers/averaged_perceptron_tagger_eng",
    ),
):
    try:
        nltk.data.find(resource)
    except LookupError:
        source = os.path.join(REPO_NLTK, bundled_path)
        destination = os.path.join(NLTK_DIR, bundled_path)
        if os.path.isdir(source):
            os.makedirs(os.path.dirname(destination), mode=0o700, exist_ok=True)
            shutil.copytree(source, destination, dirs_exist_ok=True)
        elif not nltk.download(package, download_dir=NLTK_DIR, quiet=True):
            raise RuntimeError(f"Could not download required NLTK resource: {package}")
        nltk.data.find(resource)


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