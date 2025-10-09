from openai import OpenAI

OPENAI_API_KEY = ''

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
