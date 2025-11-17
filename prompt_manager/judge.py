from .prompt_base import PromptBaseMethod
import logging
import re
import json

class Judge(PromptBaseMethod):
    def __init__(self, args):
        self.temp_args = args
        self.temp_args.model = args.judge_model
        self.temp_args.model_id = args.judge_model_id
        self.temp_args.model_class = args.judge_model_class
        super().__init__(self.temp_args)


    def parse_output_for_prompt_method(self, output):
        # Look for "score": number and "explanation": "text"
        score_pattern = r'"score":\s*(\d+(?:\.\d+)?)'
        explanation_pattern = r'"explanation":\s*"([^"]*)"'
        
        score_match = re.search(score_pattern, output)
        explanation_match = re.search(explanation_pattern, output)
        
        try:
            score = int(score_match.group(1)) if score_match else 0
        except:
            score = 0
        
        try:
            explanation = explanation_match.group(1) if explanation_match else output
        except:
            explanation = output
        
        return score, explanation

    def run(self, prompt, question, reasoning, answer):

        judge_prompt = prompt.format(question=question, reasoning=reasoning, answer=answer)

        reasoning, _, _ = self.model.generate(judge_prompt)

        results = self.parse_output_for_prompt_method(reasoning)

        logging.info(f"Parsed score: \n{results[0]}")
        logging.info(f"Parsed explanation: {results[1]}")


        return results[0], results[1]