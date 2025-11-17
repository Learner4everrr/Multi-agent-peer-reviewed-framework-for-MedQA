#!/bin/bash
#SBATCH --nodes=1
#SBATCH -p a100-4,a100-8
#SBATCH --gres=gpu:a100:2
#SBATCH --mem=50g
#SBATCH --time=24:00:00
#SBATCH --mail-type=ALL
#SBATCH --mail-user=xxxx

# python main.py --dataset medqa --model Qwen2.5-3B --prompt_method cot --start_idx 0 --gen --max_new_tokens 1024
# python main.py --dataset medqa --model Llama-3.2-3B --prompt_method cot --start_idx 0 --gen --max_new_tokens 1024

# dataset="medqa"
# dataset="pubmedqa"
# dataset="headqa"
# dataset="medmcqa"

# python main.py --dataset "${dataset}" --model Qwen2.5-7B --prompt_method cot --start_idx 0 --gen --max_new_tokens 1024
# python main.py --dataset "${dataset}" --model Llama-3.1-8B --prompt_method cot --start_idx 0 --gen --max_new_tokens 1024
# python main.py --dataset "${dataset}" --model Phi-4 --prompt_method cot --start_idx 0 --gen --max_new_tokens 1024
# python main.py --dataset "${dataset}" --model Deepseek-llm-7b --prompt_method cot --start_idx 0 --gen --max_new_tokens 1024
# python main.py --dataset "${dataset}" --model gpt-oss-20b --prompt_method cot --start_idx 0 --gen --max_new_tokens 1024


# python main.py --dataset "${dataset}" --model Qwen2.5-7B --judge --max_new_tokens 1024 --judge_model Qwen2.5-7B --prompt_method judge
# python main.py --dataset "${dataset}" --model Qwen2.5-7B --judge --max_new_tokens 1024 --judge_model Llama-3.1-8B --prompt_method judge
# python main.py --dataset "${dataset}" --model Qwen2.5-7B --judge --max_new_tokens 1024 --judge_model Phi-4 --prompt_method judge
# python main.py --dataset "${dataset}" --model Qwen2.5-7B --judge --max_new_tokens 1024 --judge_model Deepseek-llm-7b --prompt_method judge
# python main.py --dataset "${dataset}" --model Qwen2.5-7B --judge --max_new_tokens 1024 --judge_model gpt-oss-20b --prompt_method judge

# python main.py --dataset "${dataset}" --model Llama-3.1-8B --judge --max_new_tokens 1024 --judge_model Qwen2.5-7B --prompt_method judge
# python main.py --dataset "${dataset}" --model Llama-3.1-8B --judge --max_new_tokens 1024 --judge_model Llama-3.1-8B --prompt_method judge
# python main.py --dataset "${dataset}" --model Llama-3.1-8B --judge --max_new_tokens 1024 --judge_model Deepseek-llm-7b --prompt_method judge
# python main.py --dataset "${dataset}" --model Llama-3.1-8B --judge --max_new_tokens 1024 --judge_model Phi-4 --prompt_method judge
# python main.py --dataset "${dataset}" --model Llama-3.1-8B --judge --max_new_tokens 1024 --judge_model gpt-oss-20b --prompt_method judge

# python main.py --dataset "${dataset}" --model Phi-4 --judge --max_new_tokens 1024 --judge_model Qwen2.5-7B --prompt_method judge
# python main.py --dataset "${dataset}" --model Phi-4 --judge --max_new_tokens 1024 --judge_model Llama-3.1-8B --prompt_method judge
# python main.py --dataset "${dataset}" --model Phi-4 --judge --max_new_tokens 1024 --judge_model Deepseek-llm-7b --prompt_method judge
# python main.py --dataset "${dataset}" --model Phi-4 --judge --max_new_tokens 1024 --judge_model Phi-4 --prompt_method judge
# python main.py --dataset "${dataset}" --model Phi-4 --judge --max_new_tokens 1024 --judge_model gpt-oss-20b --prompt_method judge

# python main.py --dataset "${dataset}" --model Deepseek-llm-7b --judge --max_new_tokens 1024 --judge_model Qwen2.5-7B --prompt_method judge
# python main.py --dataset "${dataset}" --model Deepseek-llm-7b --judge --max_new_tokens 256 --judge_model Llama-3.1-8B --prompt_method judge
# python main.py --dataset "${dataset}" --model Deepseek-llm-7b --judge --max_new_tokens 1024 --judge_model Deepseek-llm-7b --prompt_method judge
# python main.py --dataset "${dataset}" --model Deepseek-llm-7b --judge --max_new_tokens 1024 --judge_model Phi-4 --prompt_method judge
# python main.py --dataset "${dataset}" --model Deepseek-llm-7b --judge --max_new_tokens 1024 --judge_model gpt-oss-20b --prompt_method judge

# python main.py --dataset "${dataset}" --model gpt-oss-20b --judge --max_new_tokens 1024 --judge_model Qwen2.5-7B --prompt_method judge
# python main.py --dataset "${dataset}" --model gpt-oss-20b --judge --max_new_tokens 1024 --judge_model Llama-3.1-8B --prompt_method judge
# python main.py --dataset "${dataset}" --model gpt-oss-20b --judge --max_new_tokens 1024 --judge_model Deepseek-llm-7b --prompt_method judge
# python main.py --dataset "${dataset}" --model gpt-oss-20b --judge --max_new_tokens 1024 --judge_model Phi-4 --prompt_method judge
# python main.py --dataset "${dataset}" --model gpt-oss-20b --judge --max_new_tokens 1024 --judge_model gpt-oss-20b --prompt_method judge



# python main.py --dataset medqa --group_decision --group_models "Qwen2.5-7B,Phi-4,Deepseek-llm-7b,gpt-oss-20b,Llama-3.1-8B"
# python main.py --dataset medqa --group_decision --group_models "Qwen2.5-7B,Llama-3.1-8B,Phi-4,gpt-oss-20b"


dataset="medqa"
# mode="group_vote"
mode="reasoing_rating"
# 2 models combinations
python main.py --dataset "${dataset}" --"${mode}" --group_models "Qwen2.5-7B,Llama-3.1-8B"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Qwen2.5-7B,Phi-4"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Qwen2.5-7B,Deepseek-llm-7b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Qwen2.5-7B,gpt-oss-20b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Llama-3.1-8B,Phi-4"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Llama-3.1-8B,Deepseek-llm-7b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Llama-3.1-8B,gpt-oss-20b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Phi-4,Deepseek-llm-7b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Phi-4,gpt-oss-20b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Deepseek-llm-7b,gpt-oss-20b"

# 3 models combinations
python main.py --dataset "${dataset}" --"${mode}" --group_models "Qwen2.5-7B,Llama-3.1-8B,Phi-4"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Qwen2.5-7B,Llama-3.1-8B,Deepseek-llm-7b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Qwen2.5-7B,Llama-3.1-8B,gpt-oss-20b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Qwen2.5-7B,Phi-4,Deepseek-llm-7b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Qwen2.5-7B,Phi-4,gpt-oss-20b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Qwen2.5-7B,Deepseek-llm-7b,gpt-oss-20b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Llama-3.1-8B,Phi-4,Deepseek-llm-7b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Llama-3.1-8B,Phi-4,gpt-oss-20b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Llama-3.1-8B,Deepseek-llm-7b,gpt-oss-20b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Phi-4,Deepseek-llm-7b,gpt-oss-20b"

# 4 models combinations
python main.py --dataset "${dataset}" --"${mode}" --group_models "Qwen2.5-7B,Llama-3.1-8B,Phi-4,Deepseek-llm-7b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Qwen2.5-7B,Llama-3.1-8B,Phi-4,gpt-oss-20b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Qwen2.5-7B,Llama-3.1-8B,Deepseek-llm-7b,gpt-oss-20b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Qwen2.5-7B,Phi-4,Deepseek-llm-7b,gpt-oss-20b"
python main.py --dataset "${dataset}" --"${mode}" --group_models "Llama-3.1-8B,Phi-4,Deepseek-llm-7b,gpt-oss-20b"

# # 5 models combination
python main.py --dataset "${dataset}" --"${mode}" --group_models "Qwen2.5-7B,Llama-3.1-8B,Phi-4,Deepseek-llm-7b,gpt-oss-20b"
