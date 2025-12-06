from app_ui import RegoPolicyUI
from create_faiss import CreateFAISSIndex
from rag_docbuilder import RAGDocumentBuilder
from rag_retriever import RAGRetriever
from rego_generator import RegoGenerator
from RegoValidator import RegoValidator
import faiss

# Initialize FAISS Index and necessary components

def create_faiss_index():
    faiss_obj = CreateFAISSIndex()
    faiss_obj.create_source_faiss()
    faiss_obj.create_dataset_faiss()
    faiss_obj.create_aai_source_faiss()
    return faiss_obj

def initialize_modules(faiss_obj):
    rt= RAGRetriever(faiss_obj.dp)
    rv = RegoValidator()
    rg = RegoGenerator()
    rv.setup_opa()
    rv.check_opa_version()
    return rt, rg, rv

faiss_obj = create_faiss_index()
rt, gen_rego, rv= initialize_modules(faiss_obj)
ui = RegoPolicyUI()
app = ui.build_ui()
chatbot_instance = ui.initialize_chatbot(faiss_obj, rt,faiss_obj.dp, gen_rego)
if __name__ == "__main__":
    app.launch(
        #share=True,  # Creates public URL for Colab
        debug=True,
        show_error=True,
        server_name="0.0.0.0",
        prevent_thread_lock=True,  # Allows the script to continue and print the public URL
        inline=False  # Better for Colab display
)# Launch the app - optimized for Google Colab
