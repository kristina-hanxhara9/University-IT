import sys



# This lets Python find the files inside the src folder

sys.path.append("src")



# Import the function we want to test

from web_search import search_company



# Search for a company

results = search_company("Wickes Building Supplies", n_results=5)



# Print how many results we got

print("Got", len(results), "snippets")

print()



# Print each result

for i, result in enumerate(results, 1):

    print("[", i, "]", result[:200])

    print()