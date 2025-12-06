from sentence_transformers import SentenceTransformer
import pandas as pd
import json
import faiss
class RAGDocumentBuilder:
    def __init__(self):
        # Initialize the SentenceTransformer model for embeddings
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.df = None
        # Load Excel data (multiple sheets) and extract vendor name from sheet name
    def load_excel_data(self, file_path):
        try:
            # Load the entire Excel file (all sheets)
            df= pd.read_excel(file_path, sheet_name=None)  # Load all sheets into a dictionary

            # Initialize an empty list to store dataframes with vendor name
            combined_df = []

            # Iterate over each sheet in the loaded Excel file
            for sheet_name, data in df.items():
                # Extract vendor name from the sheet name (you can adjust this if your naming convention changes)
                vendor_name = sheet_name.split("_")[0]  # Assuming the vendor name is the first part of the sheet name
                data['Vendor'] = vendor_name  # Add a new column 'Vendor' to the dataframe

                # Append the dataframe with the vendor column to the list
                combined_df.append(data)

            # Concatenate all dataframes from all sheets into one DataFrame
            combined_df = pd.concat(combined_df, ignore_index=True)


            # Drop rows with missing 'Checking Attribute' or 'MO Type'
            combined_df.dropna(subset=['ParameterShortName', 'ManagedObject'], inplace=True)

            df = self.preprocess_data(combined_df)  # Store the dataframe for future processing
            return df

        except ValueError as e:
            print(f"Error loading data from Excel: {e}")
            return None

    def get_all_vendors(self, df):
      vendors = df['Vendor'].unique()
      return vendors

    def preprocess_data(self,df):
        df.columns = df.columns.str.strip()
        df = df.drop_duplicates()

        if 'ParameterShortName' in df.columns:
            df = df[~df['ParameterShortName'].astype(str).str.lower().isin(['$instance'])]
            return df
        else:
            raise ValueError("❌ 'ParameterShortName' column not found even after reading the sheet.")
            return None

    # Load JSON dataset with Rego template
    def load_json_data(self, json_path):
        with open(json_path, 'r') as f:
            self.json_data = json.load(f)
            return self.json_data

    def create_sentences(self, df, Vendor=None):
        if df is not None and Vendor is not None:
            df['sentence'] = df.apply(
                lambda row: f"Vendor '{row['Vendor']}' has attribute '{row['ParameterShortName']}' in MO type '{row['ManagedObject']}'",
                axis=1
            )

            # Group by Vendor, MO Type, and Checking Attribute and aggregate sentences
            self.grouped_df = df.groupby(['Vendor', 'ManagedObject', 'ParameterShortName'])['sentence'].apply(lambda x: ' '.join(x)).reset_index()

            # Get the sentences as a list
            sentences = df['sentence'].tolist()
            return sentences, df
        elif Vendor is None:
            df['sentence'] = df.apply(
                lambda row: f"Attribute '{row['ParameterShortName']}'",
                axis=1
            )
            # Group by Vendor, MO Type, and Checking Attribute and aggregate sentences
            self.grouped_df = df.groupby(['ManagedObject', 'ParameterShortName'])['sentence'].apply(lambda x: ' '.join(x)).reset_index()

            # Get the sentences as a list
            sentences = df['sentence'].tolist()
            return sentences, df
        else:
            print("DataFrame is empty. Please load the data first.")
            return None, None

    def create_faiss_index(self, sentences, index_name):
        if sentences is not None:
            # Generate embeddings for the sentences
            embeddings = self.embedder.encode(sentences, convert_to_numpy=True)

            # Create a FAISS index using L2 distance (Euclidean distance)
            index = faiss.IndexFlatL2(embeddings.shape[1])
            index.add(embeddings)

            # Save the FAISS index to a file
            faiss.write_index(index, f"{index_name}.faiss")
            print(f"FAISS index created and saved as '{index_name}.faiss'")
            return index, embeddings
        else:
            print("No sentences provided to create FAISS index.")
            return None, None

    def load_json_data(self, json_path):
          with open(json_path, 'r') as f:
             self.json_data = json.load(f)
             return self.json_data

      # Define query function
    def query_rag(self, user_input, top_k=None):
          query_embedding = self.embedder.encode(user_input, convert_to_numpy=True)

          # Ensure query_embedding is 2D
          if query_embedding.ndim == 1:
              query_embedding = query_embedding.reshape(1, -1)
          top_k = index.ntotal
          distances, indices = index.search(query_embedding, top_k)
          return distances, indices

