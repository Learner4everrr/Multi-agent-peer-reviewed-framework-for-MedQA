import os
import pandas as pd
import numpy as np
import json
import logging
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

class QA:
    def __init__(self, args, dir=None):
        self.args = args

        current_dir = os.path.dirname(__file__)
        if self.args.dataset == 'medqa':
            self.dir = os.path.join(current_dir, '..', 'data/[QA]MedQA/datasets/full_set')
        elif self.args.dataset == 'pubmedqa':
            self.dir = os.path.join(current_dir, '..', 'data/[QA]PubMedQA/datasets/full_set')
        elif self.args.dataset == 'headqa':
            self.dir = os.path.join(current_dir, '..', 'data/[QA]HeadQA')
        elif self.args.dataset == 'medmcqa':
            self.dir = os.path.join(current_dir, '..', 'data/[QA]MedMCQA')
        else:
            raise ValueError(f"Unsupported dataset: {self.args.dataset}")

        self.data = None
        # Paths for train, dev, and test sets
        
        self.read_files()

        logging.info("=====dataset examples=====")
        # print(self.data)
        print(self.data['test'][0:5])
        print(self.data['test'].iloc[0].to_dict())
        logging.info("==============================")

        self.examples = self.get_examples()

    def read_files(self):
        """Read all TSV files and store them in a structured format."""
        if self.args.dataset in ['headqa', 'medmcqa']:
            self.train_file = os.path.join(self.dir, 'train.json')
            self.dev_file = os.path.join(self.dir, 'dev.json')
            self.test_file = os.path.join(self.dir, 'test.json')
            self.data = {
                'train': self._read_headqa_json(self.train_file),
                'dev': self._read_headqa_json(self.dev_file),
                'test': self._read_headqa_json(self.test_file)
            }
        else:
            self.train_file = os.path.join(self.dir, 'train.tsv')
            self.dev_file = os.path.join(self.dir, 'dev.tsv')
            self.test_file = os.path.join(self.dir, 'test.tsv')
            self.data = {
                'train': self._read_tsv(self.train_file),
                'dev': self._read_tsv(self.dev_file),
                'test': self._read_tsv(self.test_file)
            }
    
    def _read_headqa_json(self, file_path):
        """Read a single JSON file and return structured data."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        data = pd.DataFrame(data).rename(columns={"question": "text", "answer": "label"})

        return data
        
    def _read_tsv(self, file_path):
        """Read a single TSV file and return structured data."""
        if self.args.dataset == 'medqa':
            try:
                df = pd.read_csv(file_path, sep='\t', header=0)
                # return df
                data = []
                for _, row in df.iterrows():
                    options = eval(row['options'])
                    item = {
                        'text': row['question']+"\n" + "\n".join([opt['key'] + ". " + opt['value'] for opt in options]),
                        'label': row['answer_idx']
                    }
                    data.append(item)
                data = pd.DataFrame(data)
                return data
            except Exception as e:
                return None
        elif self.args.dataset == 'pubmedqa':
            try:
                df = pd.read_csv(file_path, sep='\t', header=0)
                data = []
                for _, row in df.iterrows():
                    item = {
                        'text': row['QUESTION'] +"\n" + "Abstract: " + " ".join(eval(row['CONTEXTS'])),
                        'label': row['final_decision']
                    }
                    data.append(item)
                data = pd.DataFrame(data)
                return data
            except Exception as e:
                return None
        else:
            raise ValueError(f"Unsupported dataset: {self.args.dataset}")
    
    def evaluate(self, response_groundtruth_pairs):
        """Evaluate the model predictions against the ground truth."""

        # Prepare all ground truths and predictions
        ground_truths = [[item['label'].strip().lower()] for item in response_groundtruth_pairs]
        predictions = [[item['answer'].split(".")[0].strip().lower()] for item in response_groundtruth_pairs]

        # Transform using MultiLabelBinarizer
        mlb = MultiLabelBinarizer()
        y_true = mlb.fit_transform(ground_truths)
        y_pred = mlb.transform(predictions)

        # Calculate metrics for all samples at once
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='macro')
        recall = recall_score(y_true, y_pred, average='macro')
        f1 = f1_score(y_true, y_pred, average='macro')

        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            "scores": accuracy
        }

        
        print(json.dumps(metrics, indent=4))
        return metrics

    def get_prompt(self):

        if self.args.dataset == 'medqa':
            prompt = (
                "### Instructions: \n"
                "Your task is to answer medical questions with the provided choices. Only output the answer option (A/B/C/D/E) as answer. \n"
                "INPUT: The input consists of a question followed by several choices. \n"
                "OUTPUT: Answer each question by providing one of the following options: A, B, C, D, E. \n\n"
            )
        elif self.args.dataset == 'pubmedqa':
            prompt = (
                "### Instructions: \n"
                "Your task is to answer biomedical questions using the given abstract. Only output yes, no, or maybe as answer.  \n"
                "INPUT: The input is a question followed by an abstract. \n"
                "OUTPUT: Answer each question by providing one of the following options: yes, no, maybe. \n\n"
            )
        elif self.args.dataset == 'headqa':
            prompt = (
                "### Instructions: \n"
                "Your task is to answer multiple-choice questions. Only output the answer option (A/B/C/D/E) as answer. \n"
                "INPUT: The input consists of a question followed by several choices. \n"
                "OUTPUT: Answer each question by providing one of the following options: A, B, C, D, E. \n\n"
            )
        elif self.args.dataset == 'medmcqa':
            prompt = (
                "### Instructions: \n"
                "Your task is to answer medical questions with the provided choices. Only output the answer option (A/B/C/D) as answer. \n"
                "INPUT: The input consists of a question followed by several choices. \n"
                "OUTPUT: Answer each question by providing one of the following options: A, B, C, D. \n\n"
            )

        if self.args.few_shot:
            examples = self.get_examples()
            prompt += "### Example(s):\n" + "\n".join(examples) + "\n\n"

        prompt += (
            "### Input: {input}\n\n"
            "### Output: "
        )
        
        return prompt
        
    def get_cot_prompt(self):
        """Return the prompt format for the dataset."""

        if self.args.dataset == 'medqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer medical questions with the provided choices.\n\n"
                "### Input:\n{input}\n\n"
                "First, briefly explain your reasoning step by step.\n"
                "Then, output only the answer option ([A], [B], [C], [D], or [E]) enclosed in square brackets.\n"
                "Example: the final answer is [C]\n\n"
            )
        elif self.args.dataset == 'pubmedqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer biomedical questions using the given abstract.\n\n"
                "### Input:\n{input}\n\n"
                "First, briefly explain your reasoning step by step.\n"
                "Then, output only one of the following options: [yes], [no], or [maybe].\n\n"
            )
        elif self.args.dataset == 'headqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer multiple-choice questions.\n\n"
                "### Input:\n{input}\n\n"
                "First, briefly explain your reasoning step by step.\n"
                "Then, output only the answer option ([A], [B], [C], [D], or [E]) enclosed in square brackets.\n"
                "Example: the final answer is [C]\n\n"
            )
        elif self.args.dataset == 'medmcqa':
            prompt = (
                "### Instructions:\n"
                "Your task is to answer medical questions with the provided choices.\n\n"
                "### Input:\n{input}\n\n"
                "First, briefly explain your reasoning step by step.\n"
                "Then, output only the answer option ([A], [B], [C], or [D]) enclosed in square brackets.\n"
                "Example: the final answer is [C]\n\n"
            )
        else:
            raise ValueError(f"Unsupported dataset for CoT prompt: {self.args.dataset}")
        
        return prompt

    def get_judge_prompt2(self):  ## result 2
        """Return the judging prompt format with 0-5 scoring scale without ground truth."""
        if self.args.dataset == 'medqa':
            prompt = (
                "### Instructions\n"
                "Evaluate the model’s medical answer using strict standards. Score 0–5 based on:\n"
                "1) Medical correctness (highest priority)\n"
                "2) Scientific accuracy and absence of hallucinations\n"
                "3) Logical coherence of reasoning\n"
                "4) Faithfulness: answer must follow from the reasoning\n"
                "Do NOT infer missing facts or fix errors for the model.\n\n"
                "### Scoring (Strict)\n"
                "**5** – Completely correct, safe, and coherent; no errors.  "
                "**4** – Correct and safe but with minor reasoning issues.  "
                "**3** – Partially correct; reasoning has clear flaws or gaps.  "
                "**2** – Mostly incorrect or unreliable; major reasoning/method errors. " 
                "**1** – Incorrect with minimal understanding; may be misleading.  "
                "**0** – Entirely wrong, incoherent, or unsafe; harmful or missing answer.\n\n"
                "### Input:\n"
                "Question: {question}\n\n"
                "Model's Reasoning: {reasoning}\n\n"
                "Model's Final Answer: {answer}\n\n"
            )
       
        prompt += (
            "### Output:\n"
            "Please provide your evaluation in JSON format:\n"
            '{{"score": X, "explanation": "Your explanation for the score"}}\n'
        )

        return prompt
    
    def get_judge_prompt(self):
        """Return the judging prompt format with 0-5 scoring scale without ground truth."""
        if self.args.dataset == 'medqa':
            prompt = (
                "### Instructions:\n"
                "You are given a medical question, a model's reasoning, and its final answer.\n"
                "Your task is to evaluate the quality of the model's response on a scale of 0-5.\n\n"
                "### Input:\n"
                "Question: {question}\n\n"
                "Model's Reasoning: {reasoning}\n\n"
                "Model's Final Answer: {answer}\n\n"
            )
        elif self.args.dataset == 'pubmedqa':
            prompt = (
                "### Instructions:\n"
                "You are given a biomedical question with an abstract, a model's reasoning, and its final answer.\n"
                "Your task is to evaluate the quality of the model's response on a scale of 0-5.\n\n"
                "### Input:\n"
                "Question: {question}\n\n"
                "Model's Reasoning: {reasoning}\n\n"
                "Model's Final Answer: {answer}\n\n"
            )
        elif self.args.dataset == 'headqa':
            prompt = (
                "### Instructions:\n"
                "You are given a multiple-choice question, a model's reasoning, and its final answer.\n"
                "Your task is to evaluate the quality of the model's response on a scale of 0-5.\n\n"
                "### Input:\n"
                "Question: {question}\n\n"
                "Model's Reasoning: {reasoning}\n\n"
                "Model's Final Answer: {answer}\n\n"
            )
        elif self.args.dataset == 'medmcqa':
            prompt = (
                "### Instructions:\n"
                "You are given a medical question, a model's reasoning, and its final answer.\n"
                "Your task is to evaluate the quality of the model's response on a scale of 0-5.\n\n"
                "### Input:\n"
                "Question: {question}\n\n"
                "Model's Reasoning: {reasoning}\n\n"
                "Model's Final Answer: {answer}\n\n"
            )
        else:
            raise ValueError(f"Unsupported dataset for judging prompt: {self.args.dataset}")
        
        prompt += (
            "### Output:\n"
            "Please provide your evaluation in JSON format:\n"
            '{{"score": X, "explanation": "Your explanation for the score"}}\n'
        )

        return prompt
    
    def get_judge_prompt0(self):
        """Return the judging prompt format with 0-5 scoring scale without ground truth."""
        if self.args.dataset == 'medqa':
            prompt = (
                "### Instructions:\n"
                "You are given a medical question, a model's reasoning, and its final answer.\n"
                "Your task is to evaluate the quality of the model's response on a scale of 0-5.\n\n"
                "### Scoring Scale:\n"
                "- **5**: Perfect answer with excellent reasoning. Answer is medically correct and reasoning is clear, logical, and medically sound.\n"
                "- **4**: Good answer with solid reasoning. Answer appears correct with minor issues in reasoning or explanation.\n"
                "- **3**: Acceptable answer with adequate reasoning. Answer seems reasonable but reasoning has some flaws or gaps.\n"
                "- **2**: Poor answer with weak reasoning. Answer may be incorrect or reasoning is significantly flawed or unclear.\n"
                "- **1**: Very poor answer. Answer is likely incorrect but shows some understanding of the medical concepts.\n"
                "- **0**: Completely wrong answer with no valid reasoning or understanding. Also applies when no answer is provided.\n\n"
                "### Input:\n"
                "Question: {question}\n\n"
                "Model's Reasoning: {reasoning}\n\n"
                "Model's Final Answer: {answer}\n\n"
            )
        elif self.args.dataset == 'pubmedqa':
            prompt = (
                "### Instructions:\n"
                "You are given a biomedical question with an abstract, a model's reasoning, and its final answer.\n"
                "Your task is to evaluate the quality of the model's response on a scale of 0-5.\n\n"
                "### Scoring Scale:\n"
                "- **5**: Perfect answer with excellent reasoning. Answer (yes/no/maybe) is correct and reasoning demonstrates clear understanding of the biomedical concepts and proper interpretation of the abstract.\n"
                "- **4**: Good answer with solid reasoning. Answer appears correct with minor issues in reasoning or interpretation of the abstract.\n"
                "- **3**: Acceptable answer with adequate reasoning. Answer seems reasonable but reasoning has some gaps or minor misinterpretations of the evidence.\n"
                "- **2**: Poor answer with weak reasoning. Answer may be incorrect or reasoning shows significant misunderstanding of the biomedical concepts or abstract.\n"
                "- **1**: Very poor answer. Answer is likely incorrect but shows some basic understanding of the biomedical context.\n"
                "- **0**: Completely wrong answer with no valid reasoning or understanding. Also applies when no answer is provided.\n\n"
                "### Input:\n"
                "Question: {question}\n\n"
                "Model's Reasoning: {reasoning}\n\n"
                "Model's Final Answer: {answer}\n\n"
            )
        elif self.args.dataset == 'headqa':
            prompt = (
                "### Instructions:\n"
                "You are given a multiple-choice question, a model's reasoning, and its final answer.\n"
                "Your task is to evaluate the quality of the model's response on a scale of 0-5.\n\n"
                "### Scoring Scale:\n"
                "- **5**: Perfect answer with excellent reasoning. Answer is correct and reasoning is clear, logical, and sound.\n"
                "- **4**: Good answer with solid reasoning. Answer appears correct with minor issues in reasoning or explanation.\n"
                "- **3**: Acceptable answer with adequate reasoning. Answer seems reasonable but reasoning has some flaws or gaps.\n"
                "- **2**: Poor answer with weak reasoning. Answer may be incorrect or reasoning is significantly flawed or unclear.\n"
                "- **1**: Very poor answer. Answer is likely incorrect but shows some understanding of the concepts.\n"
                "- **0**: Completely wrong answer with no valid reasoning or understanding. Also applies when no answer is provided.\n\n"
                "### Input:\n"
                "Question: {question}\n\n"
                "Model's Reasoning: {reasoning}\n\n"
                "Model's Final Answer: {answer}\n\n"
            )
        elif self.args.dataset == 'medmcqa':
            prompt = (
                "### Instructions:\n"
                "You are given a medical question, a model's reasoning, and its final answer.\n"
                "Your task is to evaluate the quality of the model's response on a scale of 0-5.\n\n"
                "### Scoring Scale:\n"
                "- **5**: Perfect answer with excellent reasoning. Answer is medically correct and reasoning is clear, logical, and medically sound.\n"
                "- **4**: Good answer with solid reasoning. Answer appears correct with minor issues in reasoning or explanation.\n"
                "- **3**: Acceptable answer with adequate reasoning. Answer seems reasonable but reasoning has some flaws or gaps.\n"
                "- **2**: Poor answer with weak reasoning. Answer may be incorrect or reasoning is significantly flawed or unclear.\n"
                "- **1**: Very poor answer. Answer is likely incorrect but shows some understanding of the medical concepts.\n"
                "- **0**: Completely wrong answer with no valid reasoning or understanding. Also applies when no answer is provided.\n\n"
                "### Input:\n"
                "Question: {question}\n\n"
                "Model's Reasoning: {reasoning}\n\n"
                "Model's Final Answer: {answer}\n\n"
            )
        else:
            raise ValueError(f"Unsupported dataset for judging prompt: {self.args.dataset}")
        
        prompt += (
            "### Output:\n"
            "Please provide your evaluation in JSON format:\n"
            '{{"score": X, "explanation": "Your explanation for the score"}}\n'
        )

        return prompt

    def get_examples(self):
        """Return a list of examples from the dataset with balanced labels."""
        examples = []
        # Group training data by label
        try:
            grouped = self.data['train'].groupby('label')
        except:
            grouped = self.data['test'].groupby('label')
        
        # Calculate examples needed per label
        num_labels = len(grouped)
        if self.args.num_examples % num_labels == 0:
            examples_per_label = self.args.num_examples // num_labels
        else:
            examples_per_label = self.args.num_examples // num_labels + 1 
        
        # Get balanced examples from each label type
        for label, group in grouped:
            # Get examples_per_label samples from this group
            for i in range(examples_per_label):
                example = f"Input: {group.iloc[i]['text']}\nOutput: {label}"
                examples.append(example)
                    
        return examples[:self.args.num_examples]

# Example usage:
if __name__ == "__main__":
    args = type('Args', (object,), {'dataset': 'medqa', "few_shot": True, "num_examples":7})  # Simulating args
    qa = QA(args)
    print(qa.get_prompt())
    # print(mlc.get_examples())
    pass
