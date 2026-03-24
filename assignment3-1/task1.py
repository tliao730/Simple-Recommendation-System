import sys
import os
import time
import random
import itertools
from pyspark.context import SparkContext

# 1. Environment and Spark Initialization
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable
sc = SparkContext("local[*]", "task1")
sc.setLogLevel("ERROR")

def minHashing(user_list, hash_params, m):
    """
    Using 100 minhash functions to generate signature for each business.
    """
    signature = []
    for a, b in hash_params:
        # Calculate minhash value for the current hash function
        min_val = min([(a * x + b) % m for x in user_list])
        signature.append(min_val)
    return signature

def generate_bands(biz_id, signature, b, r):
    """
    Using LSH to split the signature into b bands.
    """
    res = []
    for i in range(b):
        band_content = tuple(signature[i*r : (i+1)*r])
        # Key: (band_idx, band_content), Value: [business_id]
        res.append(((i, band_content), [biz_id]))
    return res

def verify(pair):
    """
    Calculate Jaccard similarity for a candidate pair.
    """
    set1 = biz_user_bc.value[pair[0]]
    set2 = biz_user_bc.value[pair[1]]
    sim = len(set1 & set2) / len(set1 | set2)
    return (pair[0], pair[1], sim)

if __name__ == "__main__":
    start_time = time.time()
    input_file = sys.argv[1]
    output_file = sys.argv[2]

    # 1. Load data
    lines = sc.textFile(input_file)
    header = lines.first()
    # Format: ('user_id', 'business_id')
    raw_rdd = lines.filter(lambda x: x != header).map(lambda x: x.split(",")).persist()

    # 2. Create User ID mapping (string -> integer) (For hashing function f(x) = (ax + b)% m to work)
    unique_users = raw_rdd.map(lambda x: x[0]).distinct().collect()
    user_mapping = {uid: i for i, uid in enumerate(unique_users)}
    user_map_bc = sc.broadcast(user_mapping)
    m = len(unique_users)

    # 3. Building the characteristic matrix
    # Format: (biz_id', [user_index1, user_index2, ...])
    # user_map_bc is a broadcast variable, so we need to use .value to access the dictionary inside it.
    biz_user_rdd = raw_rdd.map(lambda x: (x[1], user_map_bc.value[x[0]])) \
                          .groupByKey() \
                          .mapValues(list) \
                          .persist()
    
    # For verification of Jaccard similarity, we need to broadcast this dictionary for quick access.
    # Format: {'biz_id': {user_index1, ...}}
    biz_user_dict = biz_user_rdd.mapValues(set).collectAsMap()
    biz_user_bc = sc.broadcast(biz_user_dict)

    # 4. Generate Signature Matrix using MinHashing
    num_hashes = 100
    # Generate 100 random hash function parameters (a, b)
    hash_params = [(random.randint(1, 2**31-1), random.randint(0, 2**31-1)) for _ in range(num_hashes)]
    
    # Format: ('biz_id', [h1, h2, ..., h100])
    signatures_rdd = biz_user_rdd.mapValues(lambda users: minHashing(users, hash_params, m))

    # 5. LSH Banding
    b_val, r_val = 25, 4
    # Format: ((band_idx, (vals)), [biz_id1, biz_id2, ...])
    candidates = signatures_rdd.flatMap(lambda x: generate_bands(x[0], x[1], b_val, r_val)) \
                               .reduceByKey(lambda x, y: x + y) \
                               .filter(lambda x: len(x[1]) > 1)

    # 6. generate Candidate Pairs and remove duplicates
    # Format: ('biz_id1', 'biz_id2')  <-- already sorted to avoid ('biz_id2', 'biz_id1') duplicates
    candidate_pairs = candidates.flatMap(lambda x: itertools.combinations(sorted(x[1]), 2)) \
                                .distinct()

    # 7. Verify Candidate Pairs using Jaccard Similarity
    # Format: ('biz1', 'biz2', similarity)
    final_results = candidate_pairs.map(verify) \
                                   .filter(lambda x: x[2] >= 0.5) \
                                   .collect()

    # 8. Sort results by business_id_1 and then business_id_2
    final_results.sort(key=lambda x: (x[0], x[1]))

    with open(output_file, 'w') as f:
        f.write("business_id_1, business_id_2, similarity\n")
        for res in final_results:
            f.write(f"{res[0]},{res[1]},{res[2]}\n")

    print(f"Duration: {time.time() - start_time:.2f} seconds")