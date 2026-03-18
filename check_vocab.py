import struct
count = 0
with open("vocab.bin", "rb") as f:
    while True:
        data = f.read(4)
        if not data: break
        length = struct.unpack('I', data)[0]
        f.read(length)
        count += 1
print(f"Total tokens in vocab.bin: {count}")
