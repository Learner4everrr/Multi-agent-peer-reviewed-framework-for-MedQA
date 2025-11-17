from .prompt_base import PromptBaseMethod
import logging
import re

class CoT(PromptBaseMethod):
    def __init__(self, args):
        super().__init__(args)


    def parse_output_for_prompt_method(self, output):
        pattern = r'\[(.*?)\]'
        matches = re.findall(pattern, output)
        if matches:
            return matches[-1]   # 返回最后一个匹配
        return output
    

    def run(self, prompt, input):

        cot_prompt = prompt.format(input=input)

        reasoning, _, _ = self.model.generate(cot_prompt)

        answer = self.parse_output_for_prompt_method(reasoning)

        logging.info(f"Parsed response: \n{reasoning}")
        logging.info(f"Parsed answer: {answer}")


        return reasoning, answer