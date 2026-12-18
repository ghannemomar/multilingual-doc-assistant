from qdrant_client import QdrantClient, models

local = QdrantClient(path="qdrant_storage")
serveur = QdrantClient(url="http://localhost:6333")
local.migrate(serveur, recreate_on_collision=True)
local.close()
for col in serveur.get_collections().collections:
    for champ in ("lang", "topic_id", "doc_id"):
        serveur.create_payload_index(col.name, champ, models.PayloadSchemaType.KEYWORD)
    print(col.name, serveur.count(col.name).count, "points")