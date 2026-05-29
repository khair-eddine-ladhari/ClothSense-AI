from openai import OpenAI

client_openai = OpenAI()
"""import pandas as pd
import numpy as np
"""
from sklearn.manifold import TSNE
"""
import numpy as np

reviews = pd.read_csv("womens_clothing_e-commerce_reviews.csv")

reviews.head()
"""

import matplotlib.pyplot as plt






import chromadb

client_chroma = chromadb.PersistentClient(path="./chroma_db")


from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

collection=client_chroma.get_or_create_collection(name="reviews", embedding_function=OpenAIEmbeddingFunction())
                                           
                                          

import pandas as pd
reviews = pd.read_csv("womens_clothing_e-commerce_reviews.csv")

# Display the first few entries
reviews.head()


reviews_list = reviews["review_body"].tolist()









collection.add(
    documents=reviews_list,
  
    ids=[str(i) for i in range(len(reviews_list))]
)




embeddings = collection.get(include=["embeddings"])["embeddings"]



tsne = TSNE(n_components=2)
embeddings_2d = tsne.fit_transform(np.array(embeddings))

plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1])


for i, review in enumerate(reviews["review_body"]):
    plt.annotate(str(i), (embeddings_2d[i, 0], embeddings_2d[i, 1]))
plt.show()









from scipy.spatial import distance

topics=["quality",
"fit",
"style",
"comfort"]




results = collection.query(
    query_texts=topics,
  
    n_results=3,
)

print(results)




for i, topic in enumerate(topics):

    print("\n===================")
    print("TOPIC:", topic)
    print("===================")

    for doc in results["documents"][i]:
        print(doc)


first_review = "Absolutely wonderful - silky and sexy and comfortable"




def find_similar_reviews(first_review, collection, n_results=3):

    results = collection.query(
        query_texts=[first_review],
        n_results=n_results,
    )
    print(results)
    return [doc for doc in results["documents"][0]]

    



most_similar_reviews =find_similar_reviews(first_review, collection, n_results=3)
print(most_similar_reviews )