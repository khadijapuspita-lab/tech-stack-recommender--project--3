"""
====================================================================
 PROJECT 3: AI RECOMMENDATION LOGIC - TECH STACK RECOMMENDER
 DecodeLabs AI/ML Internship
====================================================================

GOAL:
    Build a content-based recommendation engine that takes a user's
    skills as input and recommends the Top-3 most relevant job roles,
    using TF-IDF vectorization + Cosine Similarity (as taught in the
    Project 3 slide deck).

ARCHITECTURE (Input -> Process -> Output):
    INPUT   : User provides 3+ skills (e.g. Python, Cloud, Automation)
    PROCESS : Skills + job-role descriptions are converted into TF-IDF
              vectors in a shared vocabulary space, then compared using
              Cosine Similarity.
    OUTPUT  : Top-N (default 3) job roles ranked by similarity score.

PIPELINE (4 steps, exactly as in the slides):
    1. Ingestion  -> capture user skills
    2. Scoring    -> TF-IDF + cosine similarity against every job role
    3. Sorting    -> sort scores descending
    4. Filtering  -> truncate to Top-N results
====================================================================
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TechStackRecommender:
    def __init__(self, csv_path: str):
        """Load the item dataset (job roles + their skill tags)."""
        self.data = pd.read_csv(csv_path)

        # TF-IDF needs the vocabulary to be built from ALL job descriptions
        # first, so that user input can later be transformed into the
        # SAME vector space (this solves the "language barrier" problem
        # explained in the slides -> vocabulary must match exactly).
        self.vectorizer = TfidfVectorizer()
        self.item_vectors = self.vectorizer.fit_transform(self.data["skills"])

    def recommend(self, user_skills: list[str], top_n: int = 3) -> pd.DataFrame:
        """
        Step 1 - Ingestion: build the user profile string from input skills.
        Step 2 - Scoring:   transform into the same TF-IDF space and
                             compute cosine similarity vs every job role.
        Step 3 - Sorting:   rank by similarity score (descending).
        Step 4 - Filtering: return only the Top-N matches.
        """
        # --- Step 1: Ingestion ---
        # Handle "Cold Start": if the user gives no usable skills,
        # we can't compute similarity (vector of zeros -> score 0 everywhere).
        if not user_skills or all(not s.strip() for s in user_skills):
            raise ValueError("Please provide at least one valid skill.")

        user_profile = " ".join(user_skills)

        # --- Step 2: Scoring ---
        user_vector = self.vectorizer.transform([user_profile])
        similarity_scores = cosine_similarity(user_vector, self.item_vectors).flatten()

        results = self.data.copy()
        results["match_score"] = similarity_scores
        results["match_percent"] = (results["match_score"] * 100).round(1)

        # --- Step 3: Sorting ---
        results = results.sort_values(by="match_score", ascending=False)

        # --- Step 4: Filtering (Top-N, avoid choice overload) ---
        top_matches = results.head(top_n)

        return top_matches[["job_role", "skills", "match_percent"]].reset_index(drop=True)


def print_recommendations(user_skills, recommendations):
    print("\n" + "=" * 60)
    print(f"USER SKILLS INPUT : {', '.join(user_skills)}")
    print("=" * 60)

    if recommendations["match_percent"].max() == 0:
        print("No matching job roles found (Cold Start).")
        print("Tip: try skills like Python, SQL, AWS, React, Docker...")
        return

    print(f"{'RANK':<6}{'JOB ROLE':<28}{'MATCH %':<10}")
    print("-" * 60)
    for i, row in recommendations.iterrows():
        print(f"{i + 1:<6}{row['job_role']:<28}{row['match_percent']}%")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    recommender = TechStackRecommender("raw_skills.csv")

    print("\n TECH STACK RECOMMENDER (Project 3 - DecodeLabs)")
    print(" Enter at least 3 skills separated by commas.")
    print(" Example: Python, Cloud Computing, Automation\n")

    raw_input_str = input("Enter your skills: ")
    user_skills = [skill.strip() for skill in raw_input_str.split(",") if skill.strip()]

    try:
        recs = recommender.recommend(user_skills, top_n=3)
        print_recommendations(user_skills, recs)
    except ValueError as e:
        print(f"Error: {e}")
