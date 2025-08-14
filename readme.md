# Insurance Policy Assistant Powered by GPT-4o-mini

## About

In the current American social climate, there is lots of resentment towards big insurance companies. Many people believe that their insurance policies are unfair and do not cover all their needs. While this may be true, many policy holders also don’t fully understand what their insurance policies cover, as the language of these policies is confusing and overly-technical. 

In Spring 2025, I took a class called Understanding Large Language Model that was structured to teach students about the evolution of Machine Learning leading up to the Large Language Models (LLMs) the world relies on today. Our final project was open ended; we were tasked to use a LLM to tackle a real world problem. I used the opportunity to create a RAG chatbot powered by GPT-4o mini and LangChain, that takes a PDF of an insurance policy as input and acts as a medium between the policy and the policyholder, translating the confusing legal terminology of the policy into a simple conversation. By giving policy holders the ability to “chat” with their policies, they will be better prepared to defend their insurance claims and make proper life decisions in correspondance with their insurance policies.

This RAG chatbot is based off of this LangChain Tutorial: https://python.langchain.com/docs/tutorials/qa_chat_history/

Once the chatbot was completed, I took the opportunity to learn about the Open AI fine tuning service. I fine-tuned GPT-4o mini on a synthetic HuggingFace dataset of 40000 questions and answers to typical policy holder questions. Finally, I compared the performance effects of using the fine-tuned model in place of the base model, by qualitatively analyzing the responses made by the two chatbot versions when given the same 10 insurance policy questions. 

## Setup 

1. Create and Activate your Python Enviorment
```sh
    python -m venv bot_env
    source bot_env/bin/activate
```

2. Download Required Packages

```sh
    pip install requirements.txt
```

3. Edit the loader on the insurance_chatbot.py to the correct path for your insurance policy PDF

4. Start the Chatbot
```
    python3 insurance_chatbot.py
```

5. When prompted, type "1" to use the chatbot with the base version of GPT-o4-mini, and "2" to input your unique fine-tuned model OAI ID. 

NOTE: See fine-tuning instructions below, to create the same fine-tuned model I used in my comparison.

## Fine Tuning

For more information about the OpenAI fine tuning service, see: https://platform.openai.com/docs/guides/fine-tuning


1. Navigate to this link https://platform.openai.com/finetune and sign in

2. Select Create

3. Download the data from https://huggingface.co/datasets/bitext/Bitext-insurance-llm-chatbot-training-dataset as a CSV

4. Add the path of the downloaded data to the output variable of convert_csv_to_jsonl.py. The fine tuning service takes a specific JSONL formatted input, so you must reformat the HuggingFace data before fine-tuning. 

5. Upload the reformatted data in the provided drop box

6. In the seed location select 5

7. In the chunk size select 10 (I increased the chunk size from default to hopefully increase the speed of fine-tuning since my dataset is relatively large,between 10k-100k training instances)

8. Leave the LR multiplier on auto, I was curious what decision the API would automatically make based on the given data. 

9. In the epoch selection, select 3. (Again, I made this choice to reduce fine-tuning time and I felt that there would not be a large problem with underfitting)

10. Finally, submit the fine tuning job




