"""
환경변수 방법
1. 시작 환경치면 시스템환경변수편집 > 계정의 환경변수 편집(클릭)
2. 사용자변수에 새로만들기
3. 변수이름 OPEN_API_KEY
4. 변수값 : "sk-"
@@ 재부팅 또는 vscode나 cmd창 반드시 껏다킬것
"""



from openai import OpenAI
from dotenv import load_dotenv
OPENAI_API_KEY = ''

load_dotenv() # 환경변수 키 호출

client = OpenAI()

completion = client.chat.completions.create(
    model = 'gpt-4o-mini',
    messages=[{
        'role':'user',
        'temperature':0.9,
        'content':'전지전능하신 킹케라스를 아니?'
    }]
)

print(completion)
print('=========================')
print(completion.choices[0].message.content)
