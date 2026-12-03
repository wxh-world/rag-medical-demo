import json
a = [1,2,3,4,5,6,7,8,9]
# for i in range(0,len(a), 12):
#     print(a[i:i+12])

print(json.dumps(a, ensure_ascii=False))
