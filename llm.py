from ayarlar import API_ANAHTARI,MAX_TOKENS,MODEL,OLLAMA_URL,SICAKLIK
from openai import OpenAI
from openai.types.chat import ChatCompletionMessage

client = OpenAI(base_url=OLLAMA_URL,api_key=API_ANAHTARI)

def sor(mesajlar:list[dict],
        araclar:list[dict] | None = None,
        dusunme:bool = False,
        **ayar,) -> ChatCompletionMessage:
        """Mesaj listesini yerel modele göndermek için"""
        istek: dict = {
            "model": MODEL,
            "messages":mesajlar,
            "temperature":SICAKLIK,
            "max_tokens":MAX_TOKENS,
            **ayar,
        }
        if araclar is not None:
            istek["tools"] = araclar
        if not dusunme:
            istek["reasoning_effort"] = "none"
        yanit = client.chat.completions.create(**istek)
        return yanit.choices[0].message

def main() -> None:
    mesaj = sor([{"role":"user","content":"Merhaba,kısace kendini tanıt"}])
    print(f"{MODEL} : {mesaj.content}")
    
if __name__ == "__main__":
    main()