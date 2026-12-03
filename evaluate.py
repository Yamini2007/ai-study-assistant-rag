"""
evaluate.py — Offline Retrieval Evaluation Across Chunk Sizes (500 / 800 / 1000).

What this script does (WITHOUT spending any Gemini API calls):
1. Ensures a 6-page B.Tech CSE study PDF (`data/sample_cs_rag_guide.pdf`) exists.
2. Indexes that PDF into an isolated ChromaDB folder (`./chroma_eval_db`) three
   separate times using chunk_size = 500, 800, and 1000 (with overlap = 100).
3. Runs 30 test questions against each index using `retrieve_chunks(..., top_k=4)`.
4. Measures:
   - Hit Rate @ 4: % of questions where a top-4 chunk matches the expected page
     AND contains at least one expected answer keyword.
   - MRR @ 4 (Mean Reciprocal Rank): rewards finding the right chunk at rank 1
     instead of rank 4.
   - Average Top-1 Similarity Score.
5. Prints a side-by-side comparison table so you can see how chunk size affects
   retrieval quality.
"""

from pathlib import Path
import time
import fitz  # PyMuPDF

from ingest import clear_database, ingest_pdf
from retriever import retrieve_chunks

EVAL_PDF_PATH = Path("./data/sample_cs_rag_guide.pdf")
EVAL_CHROMA_DIR = "./chroma_eval_db"
CHUNK_SIZES_TO_TEST = [500, 800, 1000]
CHUNK_OVERLAP = 100
TOP_K = 4

# ---------------------------------------------------------------------------
# 6-page sample study corpus (roughly 1,300-1,600 characters per page so
# chunk sizes 500, 800, and 1000 split pages differently).
# ---------------------------------------------------------------------------
SAMPLE_PAGES = [
    (
        "Page 1: Operating Systems — Processes, Threads, and Deadlocks\n\n"
        "An operating system (OS) manages hardware resources and provides services for "
        "application programs. A process is an independent program in execution with its "
        "own isolated virtual address space, program counter, registers, and open files. "
        "Because each process has separate memory, inter-process communication (IPC) "
        "requires OS mechanisms such as pipes, message queues, or shared memory.\n\n"
        "A thread, often called a lightweight process, is the smallest unit of CPU "
        "execution inside a process. Multiple threads within the same process share "
        "the code section, heap memory, and open files, while keeping separate stacks "
        "and registers. Context switching between threads is faster than switching "
        "between processes because virtual memory page tables do not need to change.\n\n"
        "CPU scheduling algorithms decide which ready process runs next. Round-Robin "
        "scheduling assigns a fixed time quantum to each process in a circular queue, "
        "making it fair and responsive for time-sharing systems. Shortest Job First (SJF) "
        "minimizes average waiting time but can cause starvation for long jobs.\n\n"
        "A deadlock occurs when a set of processes are permanently blocked because each "
        "holds a resource and waits for another resource held by another process in the "
        "set. Coffman identified four necessary conditions for deadlock: Mutual Exclusion, "
        "Hold and Wait, No Preemption, and Circular Wait. Breaking any one of these four "
        "conditions prevents deadlock. The Banker's Algorithm avoids deadlock by checking "
        "whether granting a resource request leaves the system in a safe state."
    ),
    (
        "Page 2: Database Management Systems — Normalization and Indexing\n\n"
        "A Relational Database Management System (RDBMS) stores data in structured tables "
        "consisting of rows (tuples) and columns (attributes). Normalization is the process "
        "of organizing tables to reduce data redundancy and prevent insertion, update, and "
        "deletion anomalies.\n\n"
        "First Normal Form (1NF) requires every column to hold atomic (indivisible) values "
        "with no repeating groups. Second Normal Form (2NF) requires the table to be in 1NF "
        "and eliminates partial dependencies, meaning every non-key attribute must depend "
        "on the entire composite primary key. Third Normal Form (3NF) removes transitive "
        "dependencies, ensuring non-key attributes depend only on the primary key. "
        "Boyce-Codd Normal Form (BCNF) is a stricter version of 3NF where every determinant "
        "must be a candidate key.\n\n"
        "Transactions follow the ACID properties: Atomicity (all or nothing), Consistency "
        "(valid state transitions), Isolation (concurrent transactions do not interfere), "
        "and Durability (committed changes survive system crashes via write-ahead logging).\n\n"
        "To speed up SELECT queries without scanning every row, databases use B+ Tree "
        "indexes. In a B+ Tree, internal nodes store only routing keys while all actual "
        "data pointers sit in the linked leaf nodes, making range queries extremely fast. "
        "Hash indexes provide O(1) average lookup for exact equality checks but cannot "
        "efficiently handle range conditions like BETWEEN or greater-than comparisons."
    ),
    (
        "Page 3: Computer Networks — TCP/IP, HTTP, and DNS\n\n"
        "Computer networks rely on layered protocol stacks so hardware and software from "
        "different vendors can interoperate. The TCP/IP model consists of four layers: "
        "Link Layer, Internet Layer, Transport Layer, and Application Layer.\n\n"
        "At the Transport Layer, Transmission Control Protocol (TCP) provides reliable, "
        "ordered, connection-oriented byte delivery. Before exchanging data, TCP performs "
        "a three-way handshake using SYN, SYN-ACK, and ACK packets. TCP guarantees "
        "reliability using sequence numbers, acknowledgments, retransmissions, and "
        "congestion control mechanisms like slow start.\n\n"
        "In contrast, User Datagram Protocol (UDP) is connectionless and unreliable, with "
        "minimal header overhead of just 8 bytes. Because UDP avoids handshake delays and "
        "retransmission stalls, it is preferred for real-time video streaming, online "
        "gaming, and Voice over IP (VoIP).\n\n"
        "At the Application Layer, the Domain Name System (DNS) translates human-readable "
        "domain names such as example.com into IP addresses like 93.184.216.34, typically "
        "over UDP port 53. HTTP (Hypertext Transfer Protocol) runs over TCP (or QUIC in "
        "HTTP/3) to fetch web resources. HTTPS wraps HTTP inside TLS encryption to ensure "
        "confidentiality, integrity, and server authentication using digital certificates."
    ),
    (
        "Page 4: Machine Learning Fundamentals — Bias-Variance and Regularization\n\n"
        "Supervised machine learning trains a model on labeled input-output pairs (X, y) "
        "to predict outcomes on unseen test data. Common supervised tasks include "
        "regression (predicting continuous numbers like house prices) and classification "
        "(predicting discrete categories like spam versus not spam).\n\n"
        "Model generalization depends on balancing the bias-variance tradeoff. High bias "
        "occurs when a model is too simple to capture the underlying pattern, leading to "
        "underfitting on both training and test sets. High variance occurs when a model "
        "memorizes noise in the training set, leading to overfitting: very low training "
        "error but poor test error.\n\n"
        "Regularization reduces overfitting by adding a penalty term to the loss function. "
        "L2 regularization (Ridge) adds the sum of squared weights, shrinking parameters "
        "smoothly toward zero. L1 regularization (Lasso) adds the sum of absolute weight "
        "values and produces sparse models by driving irrelevant feature weights to "
        "exact zero, effectively performing automatic feature selection.\n\n"
        "For classification evaluation, accuracy alone can be misleading on imbalanced "
        "datasets. Precision measures how many predicted positives are truly positive "
        "(TP / (TP + FP)), while Recall measures how many actual positives the model "
        "captured (TP / (TP + FN)). The F1-score is the harmonic mean of Precision and "
        "Recall."
    ),
    (
        "Page 5: Transformers, Self-Attention, and Text Embeddings\n\n"
        "The Transformer architecture, introduced in the 2017 paper 'Attention Is All You "
        "Need', replaced recurrent neural networks (RNNs) by processing all tokens in a "
        "sequence in parallel using self-attention. Because self-attention has no built-in "
        "sense of word order, positional encodings are added to token embeddings.\n\n"
        "In scaled dot-product attention, each token creates three vectors: Query (Q), "
        "Key (K), and Value (V). Attention scores are computed as the dot product of Q "
        "and K divided by the square root of the key dimension sqrt(d_k), followed by a "
        "softmax function to produce weights over the Value vectors.\n\n"
        "Dense text embeddings map sentences or paragraphs into fixed-length numerical "
        "vectors where semantic meaning corresponds to geometric proximity. For example, "
        "the sentence-transformers model all-MiniLM-L6-v2 converts any text chunk into "
        "a 384-dimensional vector. Even if two sentences use different words (such as "
        "'car' and 'automobile'), their embeddings stay close together.\n\n"
        "Cosine similarity measures the cosine of the angle between two embedding vectors, "
        "ranging from -1 to 1 (or 0 to 1 for typical normalized text vectors). Unlike "
        "Euclidean distance, cosine similarity focuses on direction rather than magnitude, "
        "making it ideal for comparing document chunks of slightly different lengths."
    ),
    (
        "Page 6: Retrieval-Augmented Generation (RAG) Architecture\n\n"
        "Large Language Models (LLMs) such as Gemini have strong reasoning ability, but "
        "they have two major limitations: a static knowledge cutoff and a tendency to "
        "hallucinate plausible-sounding facts when asked about private documents. "
        "Retrieval-Augmented Generation (RAG) solves both issues without retraining the LLM.\n\n"
        "A standard RAG pipeline has two phases: Indexing and Querying. During Indexing, "
        "documents are extracted (for example with PyMuPDF), split into overlapping chunks "
        "(such as 800 characters with 100-character overlap), embedded into vectors, and "
        "stored in a vector database like ChromaDB.\n\n"
        "During Querying, the user's question is embedded with the exact same embedding "
        "model. The vector database retrieves the top-k most similar chunks (commonly "
        "k = 4). Those retrieved chunks are stuffed into the LLM prompt as grounded "
        "context along with instructions to cite file names and page numbers.\n\n"
        "Choosing chunk size is a key design tradeoff in RAG. Very small chunks (like 200 "
        "characters) may lose surrounding context, while overly large chunks (like 2000 "
        "characters) dilute the embedding signal with multiple unrelated topics. Strict-mode "
        "prompting instructs the LLM to reply 'I don't know based on the documents' "
        "whenever the retrieved chunks do not contain the answer."
    ),
]

# ---------------------------------------------------------------------------
# 30 Test Questions (5 per page) with ground-truth page + answer keywords.
# ---------------------------------------------------------------------------
TEST_QUESTIONS = [
    # Page 1 — Operating Systems
    {
        "question": "Why is context switching faster between threads than between processes?",
        "expected_page": 1,
        "expected_keywords": ["page tables", "virtual memory", "faster"],
    },
    {
        "question": "What are the four Coffman conditions required for a deadlock?",
        "expected_page": 1,
        "expected_keywords": ["Mutual Exclusion", "Circular Wait", "No Preemption"],
    },
    {
        "question": "Which algorithm checks for a safe state to avoid deadlocks?",
        "expected_page": 1,
        "expected_keywords": ["Banker's Algorithm", "safe state"],
    },
    {
        "question": "How does Round-Robin CPU scheduling work?",
        "expected_page": 1,
        "expected_keywords": ["time quantum", "circular queue"],
    },
    {
        "question": "What mechanisms are used for inter-process communication (IPC)?",
        "expected_page": 1,
        "expected_keywords": ["pipes", "message queues", "shared memory"],
    },
    # Page 2 — DBMS
    {
        "question": "What does Second Normal Form (2NF) eliminate?",
        "expected_page": 2,
        "expected_keywords": ["partial dependencies", "composite primary key"],
    },
    {
        "question": "How is Boyce-Codd Normal Form (BCNF) defined?",
        "expected_page": 2,
        "expected_keywords": ["determinant", "candidate key"],
    },
    {
        "question": "What do the four letters in ACID stand for in database transactions?",
        "expected_page": 2,
        "expected_keywords": ["Atomicity", "Consistency", "Isolation", "Durability"],
    },
    {
        "question": "Why are B+ Tree indexes great for range queries?",
        "expected_page": 2,
        "expected_keywords": ["linked leaf nodes", "routing keys", "range queries"],
    },
    {
        "question": "What is the main limitation of a Hash index compared to a B+ Tree?",
        "expected_page": 2,
        "expected_keywords": ["BETWEEN", "range conditions", "equality"],
    },
    # Page 3 — Computer Networks
    {
        "question": "What packets are exchanged during the TCP three-way handshake?",
        "expected_page": 3,
        "expected_keywords": ["SYN", "SYN-ACK", "ACK"],
    },
    {
        "question": "What is the header overhead of UDP and why is it used for streaming?",
        "expected_page": 3,
        "expected_keywords": ["8 bytes", "VoIP", "video streaming"],
    },
    {
        "question": "Which protocol translates domain names into IP addresses and on which port?",
        "expected_page": 3,
        "expected_keywords": ["DNS", "port 53"],
    },
    {
        "question": "How does HTTPS protect HTTP traffic?",
        "expected_page": 3,
        "expected_keywords": ["TLS encryption", "digital certificates"],
    },
    {
        "question": "Name the four layers of the TCP/IP model.",
        "expected_page": 3,
        "expected_keywords": ["Link Layer", "Internet Layer", "Transport Layer"],
    },
    # Page 4 — Machine Learning
    {
        "question": "What is the difference between high bias and high variance?",
        "expected_page": 4,
        "expected_keywords": ["underfitting", "overfitting"],
    },
    {
        "question": "Why does L1 (Lasso) regularization perform automatic feature selection?",
        "expected_page": 4,
        "expected_keywords": ["sparse models", "exact zero", "absolute weight"],
    },
    {
        "question": "How does L2 (Ridge) regularization penalize model weights?",
        "expected_page": 4,
        "expected_keywords": ["squared weights", "shrinking"],
    },
    {
        "question": "How is Recall calculated in binary classification?",
        "expected_page": 4,
        "expected_keywords": ["TP / (TP + FN)", "actual positives"],
    },
    {
        "question": "What is the F1-score?",
        "expected_page": 4,
        "expected_keywords": ["harmonic mean", "Precision", "Recall"],
    },
    # Page 5 — Transformers & Embeddings
    {
        "question": "Why do Transformers add positional encodings to token embeddings?",
        "expected_page": 5,
        "expected_keywords": ["word order", "positional encodings"],
    },
    {
        "question": "What is the scaling factor used in scaled dot-product attention?",
        "expected_page": 5,
        "expected_keywords": ["sqrt(d_k)", "square root", "softmax"],
    },
    {
        "question": "How many dimensions does an all-MiniLM-L6-v2 embedding vector have?",
        "expected_page": 5,
        "expected_keywords": ["384-dimensional", "384"],
    },
    {
        "question": "Why is cosine similarity preferred over Euclidean distance for text chunks?",
        "expected_page": 5,
        "expected_keywords": ["direction", "magnitude", "different lengths"],
    },
    {
        "question": "What three vectors does each token create in self-attention?",
        "expected_page": 5,
        "expected_keywords": ["Query", "Key", "Value"],
    },
    # Page 6 — RAG Architecture
    {
        "question": "Which two LLM limitations does Retrieval-Augmented Generation solve?",
        "expected_page": 6,
        "expected_keywords": ["knowledge cutoff", "hallucinate"],
    },
    {
        "question": "What happens during the Indexing phase of a RAG pipeline?",
        "expected_page": 6,
        "expected_keywords": ["PyMuPDF", "overlapping chunks", "ChromaDB"],
    },
    {
        "question": "Why must the Querying phase use the exact same embedding model as Indexing?",
        "expected_page": 6,
        "expected_keywords": ["exact same embedding", "top-k"],
    },
    {
        "question": "What is the downside of choosing overly large chunks like 2000 characters?",
        "expected_page": 6,
        "expected_keywords": ["dilute", "unrelated topics"],
    },
    {
        "question": "What should a strict-mode RAG prompt instruct the LLM to say when an answer is missing?",
        "expected_page": 6,
        "expected_keywords": ["I don't know based on the documents"],
    },
]


def ensure_sample_study_pdf(pdf_path: Path = EVAL_PDF_PATH) -> Path:
    """Create the 6-page sample study guide PDF with PyMuPDF if it does not exist."""
    if pdf_path.exists():
        return pdf_path

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for page_text in SAMPLE_PAGES:
        page = doc.new_page(width=595, height=842)  # Standard A4 page
        text_rect = fitz.Rect(50, 50, 545, 792)
        page.insert_textbox(
            text_rect,
            page_text,
            fontsize=11,
            fontname="helv",
            lineheight=1.35,
        )
    doc.save(pdf_path)
    doc.close()
    print(f"Created sample evaluation PDF at: {pdf_path}")
    return pdf_path


def is_chunk_a_hit(chunk: dict, expected_page: int, expected_keywords: list[str]) -> bool:
    """
    A retrieved chunk counts as a HIT if:
    1. It came from the expected page, AND
    2. Its text contains at least one expected answer keyword (case-insensitive).
    """
    if chunk.get("page") != expected_page:
        return False

    chunk_text_lower = chunk.get("text", "").lower()
    return any(kw.lower() in chunk_text_lower for kw in expected_keywords)


def evaluate_chunk_size(pdf_path: Path, chunk_size: int) -> dict:
    """Index the evaluation PDF with `chunk_size` and score all 30 questions."""
    collection_name = f"eval_chunk_{chunk_size}"
    clear_database(chroma_dir=EVAL_CHROMA_DIR, collection_name=collection_name)

    start_time = time.perf_counter()
    total_chunks = ingest_pdf(
        str(pdf_path),
        chunk_size=chunk_size,
        chunk_overlap=CHUNK_OVERLAP,
        chroma_dir=EVAL_CHROMA_DIR,
        collection_name=collection_name,
    )
    index_seconds = time.perf_counter() - start_time

    hits = 0
    reciprocal_ranks: list[float] = []
    top1_similarities: list[float] = []

    for item in TEST_QUESTIONS:
        retrieved = retrieve_chunks(
            query=item["question"],
            top_k=TOP_K,
            chroma_dir=EVAL_CHROMA_DIR,
            collection_name=collection_name,
        )

        if retrieved:
            top1_similarities.append(retrieved[0]["similarity"])

        # Find the rank (1..top_k) of the first matching chunk.
        first_hit_rank = None
        for rank, chunk in enumerate(retrieved, start=1):
            if is_chunk_a_hit(
                chunk, item["expected_page"], item["expected_keywords"]
            ):
                first_hit_rank = rank
                break

        if first_hit_rank is not None:
            hits += 1
            reciprocal_ranks.append(1.0 / first_hit_rank)
        else:
            reciprocal_ranks.append(0.0)

    num_questions = len(TEST_QUESTIONS)
    return {
        "chunk_size": chunk_size,
        "total_chunks": total_chunks,
        "index_seconds": round(index_seconds, 2),
        "hits": hits,
        "total_questions": num_questions,
        "hit_rate": round((hits / num_questions) * 100, 1),
        "mrr": round(sum(reciprocal_ranks) / num_questions, 4),
        "avg_top1_sim": round(
            sum(top1_similarities) / len(top1_similarities), 4
        )
        if top1_similarities
        else 0.0,
    }


def main() -> None:
    """Run the 30-question retrieval benchmark across chunk sizes 500, 800, 1000."""
    pdf_path = ensure_sample_study_pdf()
    print(
        f"\nRunning retrieval evaluation on {len(TEST_QUESTIONS)} questions "
        f"(top_k={TOP_K}, overlap={CHUNK_OVERLAP})...\n"
    )

    results = [evaluate_chunk_size(pdf_path, size) for size in CHUNK_SIZES_TO_TEST]

    # Print formatted comparison table.
    header = (
        f"{'Chunk Size':>10} | {'Chunks':>6} | {'Index (s)':>9} | "
        f"{'Hits/30':>7} | {'Hit Rate':>9} | {'MRR@4':>7} | {'Avg Top-1 Sim':>13}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['chunk_size']:>10} | {r['total_chunks']:>6} | "
            f"{r['index_seconds']:>9.2f} | {r['hits']:>4}/{r['total_questions']:<2} | "
            f"{r['hit_rate']:>8.1f}% | {r['mrr']:>7.4f} | {r['avg_top1_sim']:>13.4f}"
        )

    best = max(results, key=lambda r: (r["hit_rate"], r["mrr"]))
    print(
        f"\nBest chunk size on this benchmark: {best['chunk_size']} chars "
        f"(Hit Rate@4 = {best['hit_rate']}%, MRR@4 = {best['mrr']})."
    )


if __name__ == "__main__":
    main()
