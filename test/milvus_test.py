from pathlib import Path

from pymilvus import MilvusClient, DataType


client = MilvusClient(str(Path(__file__).resolve().parents[1] / "data" / "milvus.db"))
# print(client.list_collections())
# 再对你的 collection 做 query / count

# coll_name = "demo_collection"
# insert_data(client, coll_name)
# client.load_collection()
# 先加载
#
#

# print("集合内所有数据已删除，集合本身还在")
coll_names = ['kb_medical_topics', 'kb_medical_chunks']
coll_name = coll_names[0]
client.load_collection(coll_name)
# # 删除全部，filter 匹配所有
client.delete(
    collection_name=coll_name,
    filter="chunk_id >= 0"
)
res = client.query(
    collection_name=coll_name,
    filter="",   # 空条件 = 匹配全部
    output_fields=[],
    limit=200     # 先看前10条，不要一次性拉2万条
)
for item in res:
    print(item, end='\n\n')

