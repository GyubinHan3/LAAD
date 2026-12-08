from transformers import AutoProcessor
from prompt import mvtec_ad_prompt
import re
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")


def find_token_ids(sample):
    # #token ids to text
    token_ids = {}
    # print(processor.tokenizer.vocab_size)
    print(processor.tokenizer.encode(sample, add_special_tokens=False))

    for i in range(151936):
        token_ids_to_text = processor.tokenizer.decode([i], skip_special_tokens=False)
        if token_ids_to_text.find(sample) != -1:
            text_to_token_ids = processor.tokenizer.encode(token_ids_to_text, add_special_tokens=False)
            token_ids[token_ids_to_text] = text_to_token_ids[0]
    return token_ids


pattern = r'\*\*(.*?)\*\*\s*:\s*(.+)'
mvtec_key_ids_list = {}
for key, value in mvtec_ad_prompt.items():
    #parse base on  **
    ad_list = re.findall(pattern, value, flags=re.MULTILINE)
    token_ids = {}
    for ad in ad_list:
        if ad[0].strip() != "":
            token_ids[ad[0]] = processor.tokenizer.encode(ad[0], add_special_tokens=False)
    # token_ids['anomal'] = processor.tokenizer.encode("anomal", add_special_tokens=False)
    # token_ids['defect'] = processor.tokenizer.encode("defect", add_special_tokens=False)
    # token_ids['GOOD'] = processor.tokenizer.encode("GOOD", add_special_tokens=False)
    mvtec_key_ids_list[key] = token_ids


if __name__ == "__main__":
    sample_dict = {}
    sample_dict["anomaly"] = processor.tokenizer.encode("anomaly", add_special_tokens=False)
    sample_dict["anomal"] = processor.tokenizer.encode("anomal", add_special_tokens=False)
    sample_dict["broken"] = processor.tokenizer.encode("broken", add_special_tokens=False)
    sample_dict["damage"] = processor.tokenizer.encode("damage", add_special_tokens=False)
    sample_dict["defect"] = processor.tokenizer.encode("defect", add_special_tokens=False)
    sample_dict["flaw"] = processor.tokenizer.encode("flaw", add_special_tokens=False)
    sample_dict["perfect"] = processor.tokenizer.encode("perfect", add_special_tokens=False)
    print(sample_dict)
    
