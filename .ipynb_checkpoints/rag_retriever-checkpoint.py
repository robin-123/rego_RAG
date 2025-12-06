import pandas as pd
import faiss
from sentence_transformers import util
import numpy as np
from sentence_transformers.util import cos_sim
from sklearn.preprocessing import MinMaxScaler

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import json

class RAGRetriever:
    def __init__(self, dp):
        """
        Initializes the Retriever class with a DataFrame.

        :param df: DataFrame containing the dataset
        """
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.dp = dp
        
    def load_faiss_index(self, index_file):
        """
        Loads the FAISS index for the given usecase from the specified directory.

        :param usecase: The name of the usecase (corresponding to the FAISS index file)
        :return: Loaded FAISS index
        """
        try:
            # Load the FAISS index from file
            index = faiss.read_index(index_file)
            print(f"FAISS index loaded from {index_file}")
            return index
        except Exception as e:
            print(f"Error loading FAISS index: {e}")
            return None

    def retrieve_row(self, query, vendor, grouped_df, top_k=5):
        """
        Retrieves the top-k closest documents from the FAISS index based on the user query.

        :param query: The user query (string)
        :param k: Number of closest matches to retrieve (default is 3)
        :return: Context dictionary for the top match
        """
        # Load the appropriate FAISS index for the usecase
        if vendor is not "Generic":
            index = self.load_faiss_index("faiss_store/faiss_index_dataset.faiss")
        else:
            index = self.load_faiss_index("faiss_store/faiss_index_aai_dataset.faiss")
        if index is None:
            return None

        # Encode the user query
        query_embedding = self.embedder.encode([query], convert_to_numpy=True)

    	# Ensure correct shape
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

    	# Check for dimension match
        if query_embedding.shape[1] != index.d:
                print(f"Dimension mismatch: query {query_embedding.shape[1]} vs index {index.d}")
                return None

    	# Search the FAISS index
        D, I = index.search(query_embedding, top_k)

    	# Filter out -1s
        valid_indices = I[0][I[0] != -1]
        if len(valid_indices) == 0:
                print("No valid matches found.")
                return None

        matched_rows = grouped_df.iloc[valid_indices]
        return self.reranking(matched_rows, query, vendor, query_embedding, top_k)

    def reranking(self, matched_rows, query, vendor, query_embedding, top_k):
      if vendor is not "Generic":
          candidate_texts = matched_rows.apply(
          lambda row: f"Vendor is {vendor} has attribute {row['ParameterShortName']} in MO Type {row['ManagedObject']}",
          axis=1
          ).tolist()
      else:
          candidate_texts = matched_rows.apply(
          lambda row: f"attribute {row['ParameterShortName']} in MO Type {row['ManagedObject']}",
          axis=1
          ).tolist()
      # Step 1: BM25 sparse retrieval
      tokenized_corpus = [doc.split() for doc in candidate_texts]
      bm25 = BM25Okapi(tokenized_corpus)
      bm25_scores = bm25.get_scores(query.split())

      # Step 2: Dense retrieval using cosine similarity
      candidate_embeddings = self.embedder.encode(candidate_texts, convert_to_numpy=True)
      dense_scores = util.cos_sim(query_embedding, candidate_embeddings)[0].numpy()
      similarities = cos_sim(query_embedding, candidate_embeddings)[0].numpy()

      # Step 3: Normalize both score sets
      scaler = MinMaxScaler()
      #normalized_bm25 = scaler.fit_transform(np.array(bm25_scores).reshape(-1, 1)).flatten()
      #normalized_dense = scaler.fit_transform(np.array(dense_scores).reshape(-1, 1)).flatten()

      combined = np.concatenate([bm25_scores, dense_scores])
      scaler.fit(combined.reshape(-1, 1))
      normalized_bm25 = scaler.transform(np.array(bm25_scores).reshape(-1, 1)).flatten()
      normalized_dense = scaler.transform(np.array(dense_scores).reshape(-1, 1)).flatten()

      # Step 4: Combine scores using weighted sum
      alpha = 0.5  # weight for BM25
      combined_scores = alpha * normalized_bm25 + (1 - alpha) * normalized_dense

      print("combined scores before boost", combined_scores)
      boost = np.array([1.0 if query == text else 0.0 for text in candidate_texts])
      combined_scores += 0.2 * boost
      print("combined scores after boost", combined_scores)

      # Step 5: Rerank and display top-k results
      top_k_indices = np.argsort(combined_scores)[::-1][:top_k]

      print(f"Query: {query}\n")
      print(f"Top {top_k} results using hybrid retrieval:")
      for rank, idx in enumerate(top_k_indices, start=1):
          print(f"Rank {rank}: Score {combined_scores[idx]:.4f} - {candidate_texts[idx]}")

      # Return top-k rows with similarity scores
      top_k_rows = matched_rows.iloc[top_k_indices].copy()
      top_k_rows['similarity_score'] = [float(combined_scores[idx]) for idx in top_k_indices]
      top_k_rows['rank'] = range(1, len(top_k_indices) + 1)
      return top_k_rows


    # Define query function
    def query_instruction(self, user_input,index):
        query_embedding = self.embedder.encode(user_input, convert_to_numpy=True)
        # Ensure query_embedding is 2D
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        top_k = index.ntotal
        distances, indices = index.search(query_embedding, top_k)
        return distances, indices

    def operator_mapping(self, raw_op):
        op_mapping = {
            "EQUALS": "==",
            "NOT EQUALS": "!=",
            "GREATER THAN": ">",
            "LESS THAN": "<",
            "GREATER THAN OR EQUALS": ">=",
            "LESS THAN OR EQUALS": "<=",
        }
        operation_symbol = op_mapping.get(raw_op.upper(), raw_op)
        return operation_symbol

    def fetch_default_val(self,row):
        #raw_operator = row["Operation"].strip().upper()
        #operation_symbol = self.operator_mapping(raw_operator)
        return row["DefaultValue"]

    def create_context(self, row, raw_op, val, params_len):
        """
        Creates a context dictionary from the best match row.

        :param row: The best match row from the DataFrame
        :return: Context dictionary
        """
        #raw_operator = row["Operation"].strip().upper()
        operation_symbol = self.operator_mapping(raw_op)

        if pd.isna(row["DistinguishName"]):
            attribute = f"{row['ManagedObject']}.{row['ParameterShortName']}"
        else:
            DistinguishName = row['DistinguishName'].replace("/",".")
            attribute = f"{DistinguishName}.{row['ParameterShortName']}"
        if params_len == 1:
          # Context for the response
          context = {
            "Vendor": row["Vendor"],
            "MOType": row["ManagedObject"],
            "Attribute": attribute,
            "Value": val,
            "Operation": operation_symbol
          }
        else:
          context = {
            "Vendor": row["Vendor"],
            "Attribute": attribute,
            "Value": val,
            "Operation": operation_symbol
          }
        return context

    def create_context_aai(self, row):
        if pd.isna(row["DistinguishName"]):
            fullname = f"{row['ManagedObject']}.{row['ParameterShortName']}"
        else:
            DistinguishName = row['DistinguishName'].replace("/", ".")
            #DistinguishName = DistinguishName.replace("-", "")  # remove hyphens entirely
            fullname = f"{DistinguishName}.{row['ParameterShortName']}"
        context = {
            "Fullname": fullname,
            "Attribute": row["ParameterShortName"],
            "MOType": row["ManagedObject"]
        }
        return context



    def retrieve_usecase(self, query):
        # Display the results
        index = self.load_faiss_index("faiss_store/faiss_index_template.faiss")
        distances, indices = self.query_instruction(query, index)
        matching_usecases = []

        if distances is not None and indices is not None:
           for idx in indices[0]:
               matching_data = self.dp.json_data[idx]  # Retrieve the matching usecase from the dataset
               matching_usecases.append(matching_data['usecase'])
               print(f"\nMatching Usecase: {matching_data['usecase']}")
               print(f"Instruction: {matching_data['instruction']}")
        else:
            print("No matching usecases found.")

        return matching_usecases
        # return 0

    def get_response_template(self, usecase, params_length, vendor):
    # First try vendor-specific exact matches
        for item in self.dp.json_data:
            if item.get("usecase") == usecase and vendor != "Generic":
                if params_length == 1:
                    return item.get("response1")
                else:
                    return item.get("response2")
    
        # If vendor is Generic, try to find a generic template for the usecase
        if vendor == "Generic":
            for item in self.dp.json_data:
                if item.get("usecase") == usecase:
                    return item.get("response3")
    
        return "No response template found for the specified usecase."

