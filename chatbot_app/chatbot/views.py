from django.shortcuts import render
from django.http import JsonResponse
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import requests

#deepseek_api = "sk-2a0c3a028ebb4594a1cf5b6a4877b4c6"

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")
model.eval()


def generate_resonse(prompt, max_length=100):
    input_ids = tokenizer.encode(prompt, return_tensors='pt')
    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_length=max_length,
            num_return_sequences=1,
            pad_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(output[0], skip_special_tokens=True)
    return response[len(prompt):].strip()  # Remove the prompt from the output


"""
url = "https://api.deepseek.com/v1/chat/completions"
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {deepseek_api}"
}

data = {
    "model": "deepseek-chat",  # Or "deepseek-reasoner" for the R1 model
    "messages": [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "Tell me a fun fact about space."}
    ],
    "temperature": 0.7,  # Controls creativity (0.0-2.0)
    "stream": False      # Set to True for streaming responses
} 
def ask_deepseek(prompt):
    try:
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()  # Raise an exception for HTTP errors (4xx or 5xx)

        if data["stream"]:
            for line in response.iter_lines():
                if line:
                    decoded_line = line.decode('utf-8')
                    print(decoded_line)
        else:
            print(response.json())
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"An error occurred: {e}")
"""
    

def chatbot(request):
    if request.method == 'POST':
        message = request.POST.get('message')
        response = generate_resonse(message, max_length=100) # ask_deepseek(message) #"Hi this is my response"

        return JsonResponse({'message': message, 'response': response})
    
    return render(request, "chatbot/chatbot.html")

