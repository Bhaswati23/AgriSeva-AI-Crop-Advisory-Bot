"""
RAG Knowledge Base for AgriSeva
Simulates a vector database with keyword-based retrieval.
In production: replace with ChromaDB / FAISS + sentence-transformers embeddings.
"""

# ── Crop Knowledge Chunks (act as vector DB documents) ──────────────────────
KNOWLEDGE_BASE = [
    # Rice
    {
        "id": "rice_001",
        "text": "Rice grows best in waterlogged clay soils with pH 5.5–7.0. Ideal temperature is 20–35°C. "
                "Requires 150–300mm rainfall during growing season. Kharif crop in India (June–November). "
                "High nitrogen (80–120 kg/ha) boosts yield. Susceptible to blast disease and brown planthopper.",
        "tags": ["rice", "paddy", "kharif", "waterlogged", "clay"]
    },
    {
        "id": "rice_002",
        "text": "Rice blast (Magnaporthe oryzae) causes diamond-shaped lesions on leaves. "
                "Treat with Tricyclazole 75WP at 0.6g/L water. Organic option: neem leaf extract spray. "
                "Ensure proper spacing and avoid excess nitrogen to prevent blast.",
        "tags": ["rice", "blast", "disease", "fungal", "treatment"]
    },
    # Wheat
    {
        "id": "wheat_001",
        "text": "Wheat is a Rabi crop grown in India from October–March. Requires cool weather (10–25°C) "
                "and well-drained loamy soil with pH 6.0–7.5. Needs 30–100cm annual rainfall. "
                "Phosphorus (60 kg/ha) and nitrogen (120 kg/ha) are critical nutrients.",
        "tags": ["wheat", "rabi", "loamy", "cool", "winter"]
    },
    # Maize
    {
        "id": "maize_001",
        "text": "Maize requires well-drained sandy loam soil with pH 5.8–7.0 and temperature 21–27°C. "
                "Drought-tolerant but needs 500–800mm water. Apply NPK 120:60:40 kg/ha. "
                "Can be grown in Kharif (June-July) and Rabi (October-November) seasons.",
        "tags": ["maize", "corn", "sandy loam", "drought", "kharif", "rabi"]
    },
    # Tomato
    {
        "id": "tomato_001",
        "text": "Tomato thrives in well-drained loamy soil, pH 6.0–7.0, temperature 20–27°C. "
                "Needs regular irrigation every 3–4 days. Apply calcium to prevent blossom end rot. "
                "Common diseases: early blight (Alternaria solani), late blight (Phytophthora infestans).",
        "tags": ["tomato", "vegetable", "loamy", "irrigation", "blight"]
    },
    {
        "id": "tomato_002",
        "text": "Tomato early blight shows as dark brown concentric ring spots on lower leaves. "
                "Caused by Alternaria solani fungus. Spray Mancozeb 75WP (2g/L) or copper oxychloride. "
                "Organic: remove infected leaves, spray neem oil (5ml/L) weekly.",
        "tags": ["tomato", "early blight", "alternaria", "disease", "fungal"]
    },
    # Soil management
    {
        "id": "soil_001",
        "text": "Acidic soils (pH below 6.0) limit nutrient availability. Apply agricultural lime "
                "(calcium carbonate) at 2–4 tonnes/ha to raise pH. Wait 2–3 weeks before planting. "
                "Organic matter (compost, green manure) improves soil structure and water retention.",
        "tags": ["soil", "ph", "acidic", "lime", "compost"]
    },
    {
        "id": "soil_002",
        "text": "Alkaline soils (pH above 7.5) cause iron and zinc deficiency — yellowing leaves. "
                "Apply sulfur at 200–500 kg/ha or gypsum. Ferrous sulfate foliar spray corrects iron deficiency. "
                "Organic matter addition and proper drainage help manage alkaline conditions.",
        "tags": ["soil", "alkaline", "ph", "zinc", "iron", "deficiency"]
    },
    # Fertilizer
    {
        "id": "fertilizer_001",
        "text": "NPK ratio guide: Nitrogen (N) promotes leaf/stem growth — use DAP or urea. "
                "Phosphorus (P) supports root development and flowering — use SSP. "
                "Potassium (K) improves fruit quality and disease resistance — use MOP. "
                "Soil testing every 2 years ensures optimal fertilizer application.",
        "tags": ["fertilizer", "npk", "nitrogen", "phosphorus", "potassium", "urea"]
    },
    # Irrigation
    {
        "id": "irrigation_001",
        "text": "Drip irrigation saves 30–50% water compared to flood irrigation. "
                "Best for vegetables, orchards, and sugarcane. Sprinkler irrigation suits wheat and maize. "
                "Critical irrigation stages: sowing, tillering, flowering, and grain filling.",
        "tags": ["irrigation", "drip", "water", "sprinkler", "water saving"]
    },
    # Pest control
    {
        "id": "pest_001",
        "text": "Integrated Pest Management (IPM): combine biological, cultural, and chemical controls. "
                "Use yellow sticky traps for whiteflies and aphids. Neem-based pesticides (Azadirachtin) "
                "are effective organic options. Introduce natural predators like ladybugs for aphid control.",
        "tags": ["pest", "ipm", "aphids", "whitefly", "organic", "neem"]
    },
    # Seasons
    {
        "id": "season_001",
        "text": "India has three crop seasons: Kharif (June–October, monsoon crops: rice, maize, cotton, soybean), "
                "Rabi (October–March, winter crops: wheat, mustard, peas, gram), "
                "Zaid (March–June, summer crops: watermelon, cucumber, bitter gourd).",
        "tags": ["season", "kharif", "rabi", "zaid", "monsoon", "calendar"]
    },
]


def get_relevant_context(query: str, top_k: int = 3) -> list[str]:
    """
    Simple keyword-based retrieval (simulates vector similarity search).
    In production: use sentence-transformers + ChromaDB/FAISS for semantic search.
    
    Args:
        query: User's question
        top_k: Number of context chunks to return
    
    Returns:
        List of relevant text chunks
    """
    query_lower = query.lower()
    scored_chunks = []

    for chunk in KNOWLEDGE_BASE:
        score = 0
        # Score by tag matches
        for tag in chunk["tags"]:
            if tag in query_lower:
                score += 2
        # Score by text keyword matches
        words = query_lower.split()
        for word in words:
            if len(word) > 3 and word in chunk["text"].lower():
                score += 1
        if score > 0:
            scored_chunks.append((score, chunk["text"]))

    # Sort by score descending
    scored_chunks.sort(key=lambda x: x[0], reverse=True)

    # Return top_k text chunks
    if scored_chunks:
        return [chunk[1] for chunk in scored_chunks[:top_k]]
    
    # Default: return general farming context if no match
    return [KNOWLEDGE_BASE[6]["text"], KNOWLEDGE_BASE[7]["text"]]


def add_to_knowledge_base(text: str, tags: list[str]):
    """
    Add new knowledge to the knowledge base (simulates vector DB insertion).
    In production: encode text with sentence-transformers and store in ChromaDB.
    """
    new_id = f"custom_{len(KNOWLEDGE_BASE):03d}"
    KNOWLEDGE_BASE.append({"id": new_id, "text": text, "tags": tags})
    return new_id
