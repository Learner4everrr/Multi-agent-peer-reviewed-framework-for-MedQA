import os
import logging
import time
import torch
from pynvml import *
import threading, time
from vllm import LLM, SamplingParams
from vllm.platforms.cuda import CudaPlatformBase 
from transformers import AutoTokenizer #, AutoModelForCausalLM

def monitor_peak_gpu_memory(interval=0.05):
    nvmlInit()
    device_count = nvmlDeviceGetCount()
    peak = [0] * device_count
    stop_flag = [False]

    def monitor():
        while not stop_flag[0]:
            for i in range(device_count):
                h = nvmlDeviceGetHandleByIndex(i)
                mem = nvmlDeviceGetMemoryInfo(h).used // (1024 ** 2)
                peak[i] = max(peak[i], mem)
            time.sleep(interval)

    thread = threading.Thread(target=monitor)
    thread.start()
    return stop_flag, peak, thread, lambda: nvmlShutdown()

class ModelManager:
    def __init__(self, args):
        self.args = args
        self.tokenizer = None
        self.model_name = args.model
        self.model_id = args.model_id
        self.model = self._init_model()
        self.sampling_params = SamplingParams(
            temperature=args.temperature,
            seed=args.seed,
            max_tokens=args.max_new_tokens
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            use_fast=True,
            padding_side="left",
        )
        
    def _init_model(self):
        """init model"""
        # if self.args.quantization is not None:
        #     self.model_path = os.makedirs(os.path.join("model_manager", "models", self.args.model_id+"_"+self.args.quantization), exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        return LLM(
            model=self.model_id,
            trust_remote_code=True,
            gpu_memory_utilization=self.args.gpu_utilization,
            tensor_parallel_size=self.args.tensor_parallel,
            max_model_len=self.args.max_new_tokens,
            quantization=self.args.quantization,
            # download_dir=self.model_path if self.args.quantization is not None else None,
            seed=self.args.seed
        )

    def generate(self, prompt) -> str:
        """unified generation interface"""
        try:
            stop_flag, peak_mem, monitor_thread, shutdown = monitor_peak_gpu_memory()

            start = time.time()
            resp = self.model.generate(prompt, self.sampling_params, use_tqdm=False)
            end = time.time()

            stop_flag[0] = True
            monitor_thread.join()
            shutdown()
            peak_memory = sum(peak_mem)  # Get the maximum peak memory across all GPUs
            logging.info(f"peak_memory: {peak_memory}")

            total_tokens = len(resp[0].outputs[0].token_ids) + len(self.tokenizer.encode(prompt))

            duration = end - start

            # latency = (end - start) / total_tokens * 1000  # 单位：ms/token
            # throughput = total_tokens / (end - start) # 单位：tokens/s

            resp = resp[0].outputs[0].text.strip().split("\n\n")[0]  # Get the first response and strip it
            return resp, peak_memory, total_tokens, duration

        except Exception as e:
            logging.error(f"Error in model generation: {str(e)}")
            return str(e)
        
        



