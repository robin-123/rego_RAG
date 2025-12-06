from rag_docbuilder import RAGDocumentBuilder
import json
import os
class CreateFAISSIndex:
    def __init__(self):
        # Initialize DocumentPreparator instance
        self.dp = RAGDocumentBuilder()

        with open("./config/config.json", "r") as f:
            config = json.load(f)

        # Load the entire Excel data (no vendor filter)
        self.excel_data = self.dp.load_excel_data(config["dataset"])
        self.json_data = self.dp.load_json_data(config["template_file"])
        self.aai_data = self.dp.load_excel_data(config["aai_dataset"])
        self.create_folder()

    def create_folder(self):
       os.makedirs("faiss_store", exist_ok=True)

    def create_source_faiss(self):
        sentences, df = self.dp.create_sentences(self.excel_data,"Vendor")
        index, doc_embeddings = self.dp.create_faiss_index(sentences,"./faiss_store/faiss_index_dataset")

    def create_dataset_faiss(self):
        index_data, data_embeddings = self.dp.create_faiss_index(self.dp.json_data, "./faiss_store/faiss_index_template")

    def create_aai_source_faiss(self):
        sentences, aai_df = self.dp.create_sentences(self.aai_data)
        index, doc_embeddings = self.dp.create_faiss_index(sentences,"./faiss_store/faiss_index_aai_dataset")

