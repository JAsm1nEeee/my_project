def simple_generator():
    yield 1
    yield 2
    yield 3


# gen = simple_generator()
# print(gen.__next__())
# print(gen.__next__())
# print(gen.__next__())
# print(gen.__next__())


# 使用 for 循环遍历生成器
for value in simple_generator():
    print(value)