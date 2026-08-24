# Tech Stack Recommender — Project 3

**AI Recommendation Logic | DecodeLabs AI/ML Internship (Batch 2026)**

A content-based recommendation engine that takes a user's skills as input and recommends the Top-3 most relevant job roles, built using **TF-IDF vectorization** and **Cosine Similarity**.

## Goal

Create a simple recommendation system based on user preferences that:
- Takes user input (skills/interests)
- Matches preferences using similarity logic
- Displays the top recommended items (job roles)

## How It Works

The system follows an **Input → Process → Output (IPO)** architecture with a 4-step ranking pipeline:

1. **Ingestion** — Capture the user's skills (minimum 3 required)
2. **Scoring** — Convert skills and job-role descriptions into TF-IDF vectors in a shared vocabulary space, then compute Cosine Similarity between the user profile and every job role
3. **Sorting** — Rank all job roles by similarity score (descending)
4. **Filtering** — Return only the Top-3 highest-scoring matches, preventing choice overload

### Why TF-IDF + Cosine Similarity?

- **TF-IDF** weights specific/descriptive skills higher than generic, frequently occurring ones
- **Cosine Similarity** measures the angle between vectors rather than raw magnitude, so it isn't biased by how many skills a job role lists — it focuses purely on how well the *orientation* of the user's interests aligns with a role

This is a **Content-Based Filtering** approach — it maps user preferences directly to item (job role) attributes, and doesn't require historical interaction data from other users, which avoids the Cold Start problem for new items.

## Files

| File | Description |
|---|---|
| `tech_stack_recommender.py` | Main script — loads the dataset, builds TF-IDF vectors, computes similarity, and prints Top-3 recommendations |
| `raw_skills.csv` | Dataset mapping 15 job roles to their associated skills |

## How to Run

```bash
pip install pandas scikit-learn
python tech_stack_recommender.py
```

When prompted, enter at least 3 skills separated by commas:

```
Enter your skills: Python, Cloud Computing, Automation
```

### Sample Output

```
USER SKILLS INPUT : Python, Cloud Computing, Automation
============================================================
RANK  JOB ROLE                    MATCH %
------------------------------------------------------------
1     System Administrator        52.2%
2     Cloud Architect             51.5%
3     DevOps Engineer             42.7%
============================================================
```

## Tech Stack

- Python
- pandas
- scikit-learn (`TfidfVectorizer`, `cosine_similarity`)

## Author

Khadija — DecodeLabs AI/ML Domain Internship, Batch 2026
