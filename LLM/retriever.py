import json
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
import random
class SQLRetriever:
    def __init__(self, split = "train", split_type = "question", data_path=None, faiss_index_path=None, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        assert split in {"train", "dev", "test"}
        assert split_type in {"question", "query"}
        self.st_model = SentenceTransformer(model_name)
        self.hf_embed = HuggingFaceEmbeddings(model_name=model_name)
        self.pairs = []
        self.docs = []
        self.vectorstore = None
        self.split_type = split_type
        self.split = split

        if faiss_index_path:
            self.vectorstore = FAISS.load_local(faiss_index_path, self.hf_embed, allow_dangerous_deserialization=True)
            print(f"Loaded FAISS index from {faiss_index_path}.")
        elif data_path:
            self._load_data(data_path)
            self._build_embeddings()
            self._build_vectorstore()
            print(f"Built new FAISS index from {data_path}.")
        else:
            raise ValueError("You must provide either 'data_path' or 'faiss_index_path'.")

    def _load_data(self, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        pairs = []
        skey = f"{self.split_type}-split"
        self.samples = []
        for entry in data:
            template_sql = min(entry["sql"], key=len)
            for sent in entry["sentences"]:
                question = sent["text"]
                this_split = sent.get(skey, entry.get(skey))
                if this_split != self.split:
                    continue
                for ph, val in sent["variables"].items():
                    question = question.replace(ph, val)
                    template_sql = template_sql.replace(ph, val)
                pairs.append((question, template_sql))
        self.pairs = pairs
        print(f"Loaded {len(pairs)} question-SQL pairs.")

    def _build_embeddings(self):
        questions = [q for q, _ in self.pairs]
        self.st_model.encode(questions, show_progress_bar=True)
        self.docs = [Document(page_content=q, metadata={"sql": sql}) for q, sql in self.pairs]
        print("Built document embeddings.")

    def _build_vectorstore(self, index_path="faiss_index"):
        self.vectorstore = FAISS.from_documents(self.docs, embedding=self.hf_embed)
        self.vectorstore.save_local(index_path)
        print(f"FAISS index saved to {index_path}.")

    def retrieve_examples(self, user_query, k = 3, strategy = "mmr"):
        if strategy == "random":
            sampled = random.sample(self.docs, k)
            examples = [(doc.page_content, doc.metadata["sql"]) for doc in sampled]
        else:
            retriever = self.vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={"k": k}
            )
            results = retriever.invoke(user_query)
            examples = [(doc.page_content, doc.metadata["sql"]) for doc in results]

        return examples

    def build_prompt(self, examples):
        prompt = ""
        for i, (q, sql) in enumerate(examples):
            prompt += f"Example {i + 1}:\nQuestion: {q}\nSQL: {sql}\n\n"
        return prompt



