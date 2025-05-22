class Grandfather:
    def __init__(self, name):
        self.name = name
        print("Grandfather __init__ 실행됨")
        print(self.name, "할아버지")
        
    babo1 = 3
    
grandfather = Grandfather("재호")
print(grandfather.babo1)

print("=============================")

class Father(Grandfather):
    def __init__(self, name):
        print("Father __init__ 실행됨")
        # super().__init__(name)
        self.name = name
        print(self.name, "아빠")
        
    babo2 = 4
    
father = Father("재현")
print(Father.babo1)
print(Father.babo2)
father.babo2 = 6
print(father.babo1)
print(father.babo2)

print("=============================")
class Son(Father):
    def __init__(self, name):
        print("Son __init__ 시작")
        super().__init__(name)
        print("Son __init__ 끝")
        a = self.babo2
        b = self.babo3
        print(a + b)
    babo3 = 5
        
son = Son('흥민')
print(son.babo1)
print(son.babo2)
print(son.babo3)

# Grandfather __init__ 실행됨
# 재호 할아버지
# 3
# =============================
# Father __init__ 실행됨
# Grandfather __init__ 실행됨
# 재현 할아버지
# 재현 아빠
# 3
# 4
# =============================
# Son __init__ 시작
# Father __init__ 실행됨
# Grandfather __init__ 실행됨
# 흥민 할아버지
# 흥민 아빠
# Son __init__ 끝
# 9
# 3
# 4
# 5
