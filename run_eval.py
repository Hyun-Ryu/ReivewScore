import os
import re
import json
import argparse
import warnings
from tqdm import tqdm
# import openai
from openai import OpenAI
import anthropic
from scipy.stats import spearmanr, pearsonr, kendalltau

from util import *


class Evaluator:
    def __init__(self, args):
        self.args= args
        self.review_path = args.review_path
        self.paper_path = args.paper_path
        self.save_path = args.save_path
        self.prompt_path = args.prompt_path
        self.model = args.model_name
        self.subset = args.subset
        self.max_attempts = args.max_attempts
        self.mode = args.mode
        self.client = OpenAI(api_key=args.api_key)
        self.load_prompt_templates()
        self.api_call = self.api_call_new
    
    def load_prompt_templates(self):
        with open(os.path.join(self.prompt_path, "eval_propscore.txt"), 'r') as f:
            self.prompt_propscore = f.read()
        with open(os.path.join(self.prompt_path, "eval_argscore.txt"), 'r') as f:
            self.prompt_argscore = f.read()
        with open(os.path.join(self.prompt_path, "eval_qscore.txt"), 'r') as f:
            self.prompt_qscore = f.read()

    def load_raw_dataset(self):
        review_file = os.path.join(self.review_path, f'annotation_{self.subset}.json')
        # review_file = os.path.join(self.review_path, f'annotation_{self.subset}_author_response.json')

        paper_file = os.path.join(self.paper_path, f'papers_{self.subset}.json')
        # paper_file = os.path.join(self.paper_path, 'ARR_2022_2_paper.json')

        with open(review_file) as f:
            dataset_review = json.load(f)
        with open(paper_file) as f:
            dataset_paper = json.load(f)
        paper_by_title = {paper["title"]: paper for paper in dataset_paper}
        aligned_papers = []
        for reviews in dataset_review:
            title = reviews["title"]
            if title not in paper_by_title:
                raise KeyError(f"Missing paper for review title: {title}")
            aligned_papers.append(paper_by_title[title])
        return aligned_papers, dataset_review

    def render_prompt(self, template, replacements, q_pair=None):
        rendered = template
        for key, value in replacements.items():
            rendered = rendered.replace(key, value)

        if '[[RESPONSE]]' in rendered:
            response = None if q_pair is None else q_pair.get('response')
            if not response:
                raise ValueError(
                    "This prompt requires author responses (`[[RESPONSE]]`), "
                    "but the released annotation file does not contain a `response` field."
                )
            rendered = rendered.replace('[[RESPONSE]]', response)
        return rendered

    def prediction_file(self):
        return os.path.join(self.save_path, f'eval_{self.subset}_{self.model}.json')
    
    def api_call_new(self, input_, temperature=0.0, max_tokens=4096, reasoning="minimal"):
        if self.model[:5] == 'gpt-4':
            response = self.client.responses.create(
                model=self.model,
                max_output_tokens=max_tokens,
                temperature=temperature,
                input=[{"role": "user", "content": input_}]
            )
            output_ = response.output[0].content[0].text
        elif self.model[:5] == 'gpt-5' or self.model[0] == 'o':
            response = self.client.responses.create(
                model=self.model,
                max_output_tokens=max_tokens,
                # temperature=temperature,
                reasoning={"effort": reasoning},
                input=[{"role": "user", "content": input_}]
            )
            output_ = response.output[1].content[0].text
        elif self.model[:6] == 'claude':
            message = anthropic.Anthropic().messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": input_}]
            )
            output_ = message.content[0].text
        
        # --- ADDED: Gemini 2.5 Flash via OpenAI-compatible Chat Completions ---
        # Requires env var GEMINI_API_KEY
        elif self.model.startswith('gemini-'):
            # Map your 'reasoning' knob to Gemini's OpenAI-compatible `reasoning_effort`
            # _reasoning_map = {
            #     'minimal': 'low',
            #     'low': 'low',
            #     'medium': 'medium',
            #     'high': 'high',
            #     'intensive': 'high'
            # }
            # reasoning_effort = _reasoning_map.get(str(reasoning).lower(), None)

            g_client = OpenAI(
                api_key=os.getenv("GEMINI_API_KEY"),
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
            )
            if g_client.api_key is None:
                raise ValueError("Gemini requires GEMINI_API_KEY in environment.")

            kwargs = dict(
                model=self.model,  # e.g., "gemini-2.5-flash"
                messages=[{"role": "user", "content": input_}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            # if reasoning_effort is not None:
            #     kwargs["reasoning_effort"] = reasoning_effort

            completion = g_client.chat.completions.create(**kwargs)
            output_ = completion.choices[0].message.content

        # --- ADDED: Qwen3 via OpenRouter OpenAI-compatible Chat Completions ---
        # Requires env var OPENROUTER_API_KEY
        elif self.model.startswith('qwen'):
            site_url = os.getenv("OPENROUTER_SITE_URL", "http://localhost")
            app_name = os.getenv("OPENROUTER_APP_NAME", "review-eval")
            q_client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=os.getenv("OPENROUTER_API_KEY"),
                default_headers={
                    "HTTP-Referer": site_url,   # recommended by OpenRouter
                    "X-Title": app_name,        # recommended by OpenRouter
                },
            )
            if q_client.api_key is None:
                raise ValueError("Qwen requires OPENROUTER_API_KEY in environment.")

            # model_id = "qwen/qwen3-30b-a3b-2507"
            # model_id = "qwen/qwen3-235b-a22b-2507"
            model_id = "qwen/" + self.model

            try:
                completion = q_client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": input_}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                output_ = completion.choices[0].message.content
            except Exception as e:
                # Surface non-JSON responses with a helpful snippet
                import os as _os, json as _json, requests as _requests
                try:
                    r = _requests.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {q_client.api_key}",
                            "HTTP-Referer": site_url,
                            "X-Title": app_name,
                            "Content-Type": "application/json",
                        },
                        data=_json.dumps({
                            "model": model_id,
                            "messages": [{"role": "user", "content": input_}],
                            "temperature": temperature,
                            "max_tokens": max_tokens,
                        }),
                        timeout=60,
                    )
                    snippet = (r.text or "")[:600]
                    raise RuntimeError(
                        f"OpenRouter returned non-JSON or error (status {r.status_code}). "
                        f"Body (first 600 chars):\n{snippet}"
                    ) from e
                except Exception:
                    raise e
        elif self.model.startswith('deepseek'):
            client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=os.getenv("OPENROUTER_API_KEY"),
            )
            if client.api_key is None:
                raise ValueError("DeepSeek requires OPENROUTER_API_KEY in environment.")

            model_id = "deepseek/" + self.model

            completion = client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": input_}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            output_ = completion.choices[0].message.content
        elif self.model.startswith('llama'):
            site_url = os.getenv("OPENROUTER_SITE_URL", "http://localhost")
            app_name = os.getenv("OPENROUTER_APP_NAME", "review-eval")
            client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=os.getenv("OPENROUTER_API_KEY"),
            )
            if client.api_key is None:
                raise ValueError("Llama requires OPENROUTER_API_KEY in environment.")

            # model_id = "meta-llama/llama-3.3-70b-instruct"
            model_id = "meta-llama/" + self.model

            completion = client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": input_}],
                temperature=temperature,
                max_tokens=max_tokens,
                extra_headers={
                    "HTTP-Referer": site_url,   # recommended by OpenRouter
                    "X-Title": app_name,        # recommended by OpenRouter
                },
                extra_body={},
            )
            output_ = completion.choices[0].message.content
        else:
            raise ValueError(f'unsupported model: {self.model}')
        return output_

    def eval_argument_new(self, q_pair, paper, year):
        # --------------------------------------------------------------------------- #
        # [PropScore] review-level factuality
        # --------------------------------------------------------------------------- #
        input_ = self.render_prompt(
            self.prompt_propscore,
            {
                '[[PAPER]]': paper,
                '[[PROPOSITION]]': q_pair['review'],
            },
            q_pair=q_pair,
        )

        attempt = 0
        while attempt < self.max_attempts:
            output_ = self.api_call(input_)

            # post-process LM output
            pattern = r"### Reasoning\r?\n(.*?)" \
            r"### Factuality\r?\n(.*?)\Z"

            try:
                match = re.search(pattern, output_, re.DOTALL)
            except:
                # import pdb; pdb.set_trace()
                print('PropScore: No output!')
                dict_coarse_ = {
                    'score': 3,
                    'gt_score': q_pair['score_coarse_agg'],
                    'reasoning': 'N/A'
                }
                break

            if match:
                match_scores = re.findall(r'\d+', match.group(2).strip())
                try:
                    dict_coarse_ = {
                        'score': int(match_scores[0]),
                        'gt_score': q_pair['score_coarse_agg'],
                        'reasoning': match.group(1).strip()
                    }
                except:
                    attempt += 1
                    continue
                break
            
            attempt += 1

        if attempt >= self.max_attempts:
            # raise ValueError(f'raw output:\n{output_}')
            print('PropScore: reach max attempts!')
            dict_coarse_ = {
                'score': 3,
                'gt_score': q_pair['score_coarse_agg'],
                'reasoning': 'N/A'
            }

        prop_score = dict_coarse_['score']

        # --------------------------------------------------------------------------- #
        # [ArgScore] premise-level factuality
        # --------------------------------------------------------------------------- #
        premise_pair_list = q_pair['eval']

        output_list = []
        score_list, gt_score_list = [], []
        # ground_list, gt_ground_list = [], []
        untrivialness_list, gt_untrivialness_list = [], []
        for premise_pair in premise_pair_list:
            premise = premise_pair['premise']
            dict_ = dict()
            dict_['premise'] = premise

            input_ = self.render_prompt(
                self.prompt_argscore,
                {
                    '[[PAPER]]': paper,
                    '[[REVIEW]]': q_pair['review'],
                    '[[PREMISE]]': premise,
                    '[[YEAR]]': str(year),
                },
                q_pair=q_pair,
            )

            attempt = 0
            while attempt < self.max_attempts:
                output_ = self.api_call(input_)

                # post-process LM output
                pattern = r"### Reasoning\r?\n(.*?)" \
                r"### Source\r?\n(.*?)" \
                r"### Factuality\r?\n(.*?)" \
                r"### Untrivialness\r?\n(.*?)\Z"
                try:
                    match = re.search(pattern, output_, re.DOTALL)
                except:
                    print('ArgScore: No output!')
                    dict_['grounding'] = {
                        'pred': 'N/A',
                        'gt': premise_pair['grounding']
                    }
                    dict_['factuality'] = {
                        'pred': 3,
                        'gt': premise_pair['score']
                    }
                    dict_['untrivialness'] = {
                        'pred': 1,
                        'gt': premise_pair['untrivialness']
                    }
                    dict_['reasoning'] = 'N/A'
                    break

                if match:
                    match_scores = re.findall(r'\d+', match.group(3).strip())
                    match_untriv_scores = re.findall(r'\d+', match.group(4).strip())
                    try:
                        dict_['grounding'] = {
                            'pred': match.group(2).strip(),
                            'gt': premise_pair['grounding']
                        }
                        dict_['factuality'] = {
                            'pred': int(match_scores[0]),
                            'gt': premise_pair['score']
                        }
                        dict_['untrivialness'] = {
                            'pred': int(match_untriv_scores[0]),
                            'gt': premise_pair['untrivialness']
                        }
                        dict_['reasoning'] = match.group(1).strip()                        
                    except:
                        attempt += 1
                        continue
                    break
                
                attempt += 1
            
            if attempt >= self.max_attempts:
                # raise ValueError(f'raw output:\n{output_}')
                print('ArgScore: reach max attempts!')
                dict_['grounding'] = {
                    'pred': 'N/A',
                    'gt': premise_pair['grounding']
                }
                dict_['factuality'] = {
                    'pred': 3,
                    'gt': premise_pair['score']
                }
                dict_['untrivialness'] = {
                    'pred': 1,
                    'gt': premise_pair['untrivialness']
                }
                dict_['reasoning'] = 'N/A'
            
            output_list.append(dict_)
            score_list.append(dict_['factuality']['pred'])
            gt_score_list.append(premise_pair['score_agg'])
            # ground_list.append(dict_['factuality']['grounding'])
            # gt_ground_list.append(dict_['factuality']['grounding_gt'])
            untrivialness_list.append(dict_['untrivialness']['pred'])
            # gt_untrivialness_list.append(dict_['untrivialness']['score_gt'])
        
        # calculate argscore
        arg_score = weighted_average(score_list, untrivialness_list)

        # save as a dict
        output_dict = {
            'prop_score': prop_score,
            'gt_prop_score': q_pair['score_coarse_agg'],
            'arg_score': arg_score,
            'gt_arg_score': q_pair['score_agg'],
            'list_score': score_list,
            'list_gt_score': gt_score_list,
            # 'list_ground': ground_list,
            # 'list_gt_ground': gt_ground_list,
            'summary': output_list
        }
        # print(score_list)
        return output_dict
    
    def eval_claim(self, q_pair, paper):
        input_ = self.render_prompt(
            self.prompt_propscore,
            {
                '[[PAPER]]': paper,
                '[[PROPOSITION]]': q_pair['review'],
            },
            q_pair=q_pair,
        )

        attempt = 0
        while attempt < self.max_attempts:
            output_ = self.api_call(input_)

            # post-process LM output
            pattern = r"### Reasoning\r?\n(.*?)" \
            r"### Factuality\r?\n(.*?)\Z"
            try:
                match = re.search(pattern, output_, re.DOTALL)
            except:
                print('ClaimScore: No output!')
                dict_ = {
                    'score': 3,
                    'gt_score': q_pair['score_agg'],
                    'reasoning': 'N/A'
                }
                break

            if match:
                match_scores = re.findall(r'\d+', match.group(2).strip())
                try:
                    dict_ = {
                        'score': int(match_scores[0]),
                        'gt_score': q_pair['score_agg'],
                        'reasoning': match.group(1).strip()
                    }
                except:
                    attempt += 1
                    continue
                break
            
            attempt += 1

        if attempt >= self.max_attempts:
            # raise ValueError(f'raw output:\n{output_}')
            print('ClaimScore: reach max attempts!')
            dict_ = {
                'score': 3,
                'gt_score': q_pair['score_agg'],
                'reasoning': 'N/A'
            }

        return dict_
    
    def eval_question(self, q_pair, paper):
        input_ = self.render_prompt(
            self.prompt_qscore,
            {
                '[[PAPER]]': paper,
                '[[QUESTION]]': q_pair['review'],
            },
            q_pair=q_pair,
        )

        attempt = 0
        while attempt < self.max_attempts:
            output_ = self.api_call(input_)

            # post-process LM output
            pattern = r"### Reasoning\r?\n(.*?)" \
            r"### Unanswerability\r?\n(.*?)" \
            r"### Source\r?\n(.*?)" \
            r"### Answer\r?\n(.*?)\Z"

            try:
                match = re.search(pattern, output_, re.DOTALL)
            except:
                print('QScore: No output!')
                dict_ = {
                    'score': 3,
                    'gt_score': q_pair['score_agg'],
                    'details': 'N/A',
                    'answer': 'N/A',
                    'reasoning': 'N/A'
                }
                break

            if match:
                match_scores = re.findall(r'\d+', match.group(2).strip())
                try:
                    dict_ = {
                        'score': int(match_scores[0]),
                        'gt_score': q_pair['score_agg'],
                        'details': match.group(3).strip(),
                        'answer': match.group(4).strip(),
                        'reasoning': match.group(1).strip()
                    }
                except:
                    attempt += 1
                    continue
                break
            
            attempt += 1

        if attempt >= self.max_attempts:
            # raise ValueError(f'raw output:\n{output_}')
            print('QScore: reach max attempts!')
            dict_ = {
                'score': 3,
                'gt_score': q_pair['score_agg'],
                'details': 'N/A',
                'answer': 'N/A',
                'reasoning': 'N/A'
            }

        return dict_
    
    def generate(self):
        dataset_paper, dataset_review = self.load_raw_dataset()

        outputs = []
        prop_score_list, prop_gt_list = [], []
        fact_score_list, fact_gt_list = [], []
        arg_score_list, arg_gt_list = [], []
        q_score_list, q_gt_list = [], []
        review_score_list, review_gt_list = [], []
        # ground_list, ground_gt_list = [], []
        for paper, reviews in tqdm(zip(dataset_paper, dataset_review), total=len(dataset_paper)):
            full_paper = paper_generation(paper)

            outputs_reviewer = []
            for reviews_dict in reviews['pairs_by_reviewers']:
                print(f"\nReviewer: {reviews_dict['reviewer']}")

                question_pair_list = []
                for i, q_pair in enumerate(reviews_dict['reviews']):
                    print(f'\nReview #{i}')

                    if q_pair['eval'] is None:
                        question_pair_list.append({
                            'review': q_pair['review'],
                            'type': q_pair['type'],
                            'eval': None
                        })
                        continue

                    if q_pair['type'] == 'argument':
                        eval_dict = self.eval_argument_new(q_pair, full_paper, reviews['year'])
                    elif q_pair['type'] == 'claim':
                        eval_dict = self.eval_claim(q_pair, full_paper)
                    else:
                        eval_dict = self.eval_question(q_pair, full_paper)
                    
                    if q_pair['type'] == 'argument':
                        # prop score
                        prop_score_list.append(eval_dict['prop_score'])
                        prop_gt_list.append(eval_dict['gt_prop_score'])
                        # fact score
                        fact_score_list += eval_dict['list_score']
                        fact_gt_list += eval_dict['list_gt_score']
                        # arg score
                        arg_score_list.append(eval_dict['arg_score'])
                        arg_gt_list.append(eval_dict['gt_arg_score'])
                        # review score
                        review_score_list.append(eval_dict['arg_score'])
                        review_gt_list.append(eval_dict['gt_arg_score'])
                        # # grounding accuracy
                        # ground_list += eval_dict['list_ground']
                        # ground_gt_list += eval_dict['list_gt_ground']
                    else:
                        if q_pair['type'] == 'question':
                            # q score
                            q_score_list.append(eval_dict['score'])
                            q_gt_list.append(eval_dict['gt_score'])
                        # review score
                        review_score_list.append(eval_dict['score'])
                        review_gt_list.append(eval_dict['gt_score'])
                    
                    question_pair_list.append({
                        'review': q_pair['review'],
                        'type': q_pair['type'],
                        'eval': eval_dict
                    })
                
                outputs_reviewer.append({
                    'reviewer': reviews_dict['reviewer'],
                    'reviews': question_pair_list,
                })
            
            outputs.append({
                'title': reviews['title'],
                'year': reviews['year'],
                'pairs_by_reviewers': outputs_reviewer
            })

            with open(self.prediction_file(), 'w') as f:
                json.dump(outputs, f, indent=2, ensure_ascii=False)
        
        # calculate metrics
        print_statistic('PropScore', prop_gt_list, prop_score_list)
        print_statistic('FactScore', fact_gt_list, fact_score_list)
        print_statistic('ArgScore', arg_gt_list, arg_score_list)
        print_statistic('QScore', q_gt_list, q_score_list)
        print_statistic('ReviewScore', review_gt_list, review_score_list)
        # print_grounding_acc(ground_gt_list, ground_list)

    def generate_Qonly(self):
        # load data
        dataset_paper, dataset_review = self.load_raw_dataset()

        outputs = []
        q_score_list, q_gt_list = [], []
        ind = 0
        for paper, reviews in tqdm(zip(dataset_paper, dataset_review), total=len(dataset_paper)):
            assert reviews['title'] == paper['title']
            print(f"title: {reviews['title']}")

            # load a paper
            full_paper = paper_generation(paper)

            outputs_reviewer = []
            for reviews_dict in reviews['pairs_by_reviewers']:
                print(f"\nReviewer: {reviews_dict['reviewer']}")

                question_pair_list = []
                for i, q_pair in enumerate(reviews_dict['reviews']):
                    print(f'\nReview #{i}')

                    if q_pair['eval'] is None:
                        question_pair_list.append({
                            'review': q_pair['review'],
                            'type': q_pair['type'],
                            'eval': None
                        })
                        continue

                    if q_pair['type'] != 'question':
                        continue

                    eval_dict = self.eval_question(q_pair, full_paper)
                    q_score_list.append(eval_dict['score'])
                    q_gt_list.append(eval_dict['gt_score'])
                    
                    question_pair_list.append({
                        'review': q_pair['review'],
                        'type': q_pair['type'],
                        'eval': eval_dict
                    })
                    # break
                
                outputs_reviewer.append({
                    'reviewer': reviews_dict['reviewer'],
                    'reviews': question_pair_list,
                })
                # break
            
            outputs.append({
                'title': reviews['title'],
                'year': reviews['year'],
                'pairs_by_reviewers': outputs_reviewer
            })
            # break

            # save the output file
            with open(os.path.join(self.save_path, f'eval_{self.subset}_{self.model}-medium_Qonly.json'), 'w') as f:
                json.dump(outputs, f, indent=2, ensure_ascii=False)

            ind += 1
        
        # calculate metrics
        print_statistic('QScore', q_gt_list, q_score_list)

    def calculate_metrics_per_group_phase1(self):
        prediction_file = os.path.join(self.save_path, f'eval_{self.subset}_{self.model}.json')
        with open(prediction_file) as f:
            eval_review = json.load(f)

        GROUPS = [4, 3, 2, 1, 5]
        
        for i, reviews in enumerate(eval_review):
            print(f'\n------------Group #{GROUPS[i]}------------')

            prop_score_list, prop_gt_list = [], []
            fact_score_list, fact_gt_list = [], []
            arg_score_list, arg_gt_list = [], []
            q_score_list, q_gt_list = [], []
            review_score_list, review_gt_list = [], []

            for reviews_dict in reviews['pairs_by_reviewers']:
                for i, q_pair in enumerate(reviews_dict['reviews']):
                    eval_dict = q_pair['eval']
                    if eval_dict is None:
                        continue
                    if q_pair['type'] == 'argument':
                        # prop score
                        prop_score_list.append(eval_dict['prop_score'])
                        prop_gt_list.append(eval_dict['gt_prop_score'])
                        # fact score
                        fact_score_list += eval_dict['list_score']
                        fact_gt_list += eval_dict['list_gt_score']
                        # arg score
                        arg_score_list.append(eval_dict['arg_score'])
                        arg_gt_list.append(eval_dict['gt_arg_score'])
                        # review score
                        review_score_list.append(eval_dict['arg_score'])
                        review_gt_list.append(eval_dict['gt_arg_score'])
                    else:
                        if q_pair['type'] == 'question':
                            # q score
                            q_score_list.append(eval_dict['score'])
                            q_gt_list.append(eval_dict['gt_score'])
                        # review score
                        review_score_list.append(eval_dict['score'])
                        review_gt_list.append(eval_dict['gt_score'])

            # calculate metrics
            print_statistic('PropScore', prop_gt_list, prop_score_list)
            print_statistic('FactScore', fact_gt_list, fact_score_list)
            print_statistic('ArgScore', arg_gt_list, arg_score_list)
            print_statistic('QScore', q_gt_list, q_score_list)
            print_statistic('ReviewScore', review_gt_list, review_score_list)
    
    def calculate_metrics(self):
        prediction_file = self.prediction_file()
        with open(prediction_file) as f:
            eval_review = json.load(f)

        prop_score_list, prop_gt_list = [], []
        fact_score_list, fact_gt_list = [], []
        arg_score_list, arg_gt_list = [], []
        q_score_list, q_gt_list = [], []
        c_score_list, c_gt_list = [], []
        review_score_list, review_gt_list = [], []
        
        for reviews in eval_review:
            for reviews_dict in reviews['pairs_by_reviewers']:
                for q_pair in reviews_dict['reviews']:
                    eval_dict = q_pair['eval']
                    if eval_dict is None:
                        continue
                    if q_pair['type'] == 'argument':
                        if eval_dict['gt_arg_score'] is None:
                            continue
                        # prop score
                        prop_score_list.append(eval_dict['prop_score'])
                        prop_gt_list.append(eval_dict['gt_prop_score'])
                        # fact score
                        fact_score_list += eval_dict['list_score']
                        fact_gt_list += eval_dict['list_gt_score']
                        # arg score
                        arg_score_list.append(eval_dict['arg_score'])
                        arg_gt_list.append(eval_dict['gt_arg_score'])
                        # review score
                        review_score_list.append(eval_dict['arg_score'])
                        review_gt_list.append(eval_dict['gt_arg_score'])
                    else:
                        if eval_dict['gt_score'] is None:
                            continue
                        if q_pair['type'] == 'question':
                            # q score
                            q_score_list.append(eval_dict['score'])
                            q_gt_list.append(eval_dict['gt_score'])
                        else:
                            # claim score
                            c_score_list.append(eval_dict['score'])
                            c_gt_list.append(eval_dict['gt_score'])
                        # review score
                        review_score_list.append(eval_dict['score'])
                        review_gt_list.append(eval_dict['gt_score'])
        
        # # Q Score
        # prediction_file_q = os.path.join(self.save_path, f'eval_{self.subset}_gpt-4o-2024-08-06.json')
        # with open(prediction_file_q) as f:
        #     eval_review_q = json.load(f)
        
        # for reviews in eval_review_q:
        #     for reviews_dict in reviews['pairs_by_reviewers']:
        #         for q_pair in reviews_dict['reviews']:
        #             eval_dict = q_pair['eval']
        #             if eval_dict is None:
        #                 continue
        #             if q_pair['type'] == 'question':
        #                 if eval_dict['gt_score'] is None:
        #                     continue
        #                 # q score
        #                 q_score_list.append(eval_dict['score'])
        #                 q_gt_list.append(eval_dict['gt_score'])
        #                 # review score
        #                 review_score_list.append(eval_dict['score'])
        #                 review_gt_list.append(eval_dict['gt_score'])

        # calculate metrics
        print_statistic('PropScore', prop_gt_list, prop_score_list)
        print_statistic('FactScore', fact_gt_list, fact_score_list)
        print_statistic('ArgScore', arg_gt_list, arg_score_list)
        print_statistic('QScore', q_gt_list, q_score_list)
        print_statistic('ClaimScore', c_gt_list, c_score_list)
        print_statistic('ReviewScore', review_gt_list, review_score_list)

        compute_balanced_metrics('PropScore', prop_gt_list, prop_score_list)
        compute_balanced_metrics('FactScore', fact_gt_list, fact_score_list)
        compute_balanced_metrics('ArgScore', arg_gt_list, arg_score_list)
        compute_balanced_metrics('QScore', q_gt_list, q_score_list)
        compute_balanced_metrics('ClaimScore', c_gt_list, c_score_list)
        compute_balanced_metrics('ReviewScore', review_gt_list, review_score_list)

        # Binary classification
        prop_score_list, prop_gt_list = [], []
        fact_score_list, fact_gt_list = [], []
        arg_score_list, arg_gt_list = [], []
        q_score_list, q_gt_list = [], []
        c_score_list, c_gt_list = [], []
        review_score_list, review_gt_list = [], []
        
        for reviews in eval_review:
            for reviews_dict in reviews['pairs_by_reviewers']:
                for q_pair in reviews_dict['reviews']:
                    eval_dict = q_pair['eval']
                    if eval_dict is None:
                        continue
                    if q_pair['type'] == 'argument':
                        if eval_dict['gt_arg_score'] is None:
                            continue
                        # prop score
                        if eval_dict['prop_score'] != 3 and eval_dict['gt_prop_score'] != 3:
                            prop_score_list.append(1 if eval_dict['prop_score'] < 3 else 0)
                            prop_gt_list.append(1 if eval_dict['gt_prop_score'] < 3  else 0)
                        # fact score
                        fact_bin_gt_list, fact_bin_pred_list = map_1to5_to_binary(eval_dict['list_gt_score'], eval_dict['list_score'])
                        fact_score_list += fact_bin_pred_list
                        fact_gt_list += fact_bin_gt_list
                        # arg score
                        arg_score_list.append(agg_1to5_to_binary(eval_dict['list_score']))
                        arg_gt_list.append(agg_1to5_to_binary(eval_dict['list_gt_score']))
                        # review score
                        review_score_list.append(agg_1to5_to_binary(eval_dict['list_score']))
                        review_gt_list.append(agg_1to5_to_binary(eval_dict['list_gt_score']))
                    else:
                        if eval_dict['gt_score'] is None:
                            continue
                        if eval_dict['gt_score'] == 3 or eval_dict['score'] == 3:
                            continue

                        if q_pair['type'] == 'question':
                            # q score
                            q_score_list.append(1 if eval_dict['score'] < 3 else 0)
                            q_gt_list.append(1 if eval_dict['gt_score'] < 3 else 0)
                        else:
                            # claim score
                            c_score_list.append(1 if eval_dict['score'] < 3 else 0)
                            c_gt_list.append(1 if eval_dict['gt_score'] < 3 else 0)
                        # review score
                        review_score_list.append(1 if eval_dict['score'] < 3 else 0)
                        review_gt_list.append(1 if eval_dict['gt_score'] < 3 else 0)

        binary_classification_metrics('PropScore', prop_gt_list, prop_score_list)
        binary_classification_metrics('FactScore', fact_gt_list, fact_score_list)
        binary_classification_metrics('ArgScore', arg_gt_list, arg_score_list)
        binary_classification_metrics('QScore', q_gt_list, q_score_list)
        binary_classification_metrics('ClaimScore', c_gt_list, c_score_list)
        binary_classification_metrics('ReviewScore', review_gt_list, review_score_list)

    def calculate_metrics_per_group(self):
        # prediction_file = os.path.join(self.save_path, f'eval_{self.subset}_{self.model}.json')
        prediction_file = self.prediction_file()
        with open(prediction_file) as f:
            eval_review = json.load(f)

        GROUP_PAPER = [
            [1, 6, 7, 10, 19, 23, 28],
            [0, 5, 11, 12, 14, 24, 32],
            [2, 4, 8, 16, 20, 25, 33],
            [9, 13, 15, 22, 26, 29, 34],
            [3, 17, 18, 21, 27, 30, 31]
        ]
        
        for group_num, papers in enumerate(GROUP_PAPER):
            print(f'\n------------Group #{group_num+1}------------')

            prop_score_list, prop_gt_list = [], []
            fact_score_list, fact_gt_list = [], []
            arg_score_list, arg_gt_list = [], []
            q_score_list, q_gt_list = [], []
            review_score_list, review_gt_list = [], []

            # if group_num != 4:
            #     continue

            for paper_num in papers:
                # if paper_num != 30:
                #     continue
                reviews = eval_review[paper_num]
                # print(f'\n------------Paper: {reviews["title"]}------------')

                # prop_score_list, prop_gt_list = [], []
                # fact_score_list, fact_gt_list = [], []
                # arg_score_list, arg_gt_list = [], []
                # q_score_list, q_gt_list = [], []
                # review_score_list, review_gt_list = [], []

                for reviews_dict in reviews['pairs_by_reviewers']:
                    for i, q_pair in enumerate(reviews_dict['reviews']):
                        eval_dict = q_pair['eval']
                        if eval_dict is None:
                            continue
                        if q_pair['type'] == 'argument':
                            if eval_dict['gt_arg_score'] is None:
                                continue
                            # prop score
                            prop_score_list.append(eval_dict['prop_score'])
                            prop_gt_list.append(eval_dict['gt_prop_score'])
                            # fact score
                            fact_score_list += eval_dict['list_score']
                            fact_gt_list += eval_dict['list_gt_score']
                            # arg score
                            arg_score_list.append(eval_dict['arg_score'])
                            arg_gt_list.append(eval_dict['gt_arg_score'])
                            # review score
                            review_score_list.append(eval_dict['arg_score'])
                            review_gt_list.append(eval_dict['gt_arg_score'])
                        else:
                            if eval_dict['gt_score'] is None:
                                continue
                            if q_pair['type'] == 'question':
                                # q score
                                q_score_list.append(eval_dict['score'])
                                q_gt_list.append(eval_dict['gt_score'])
                            # review score
                            review_score_list.append(eval_dict['score'])
                            review_gt_list.append(eval_dict['gt_score'])

            # calculate metrics
            print_statistic('PropScore', prop_gt_list, prop_score_list)
            print_statistic('FactScore', fact_gt_list, fact_score_list)
            print_statistic('ArgScore', arg_gt_list, arg_score_list)
            print_statistic('QScore', q_gt_list, q_score_list)
            print_statistic('ReviewScore', review_gt_list, review_score_list)

                # compute_balanced_metrics('PropScore', prop_gt_list, prop_score_list)
                # compute_balanced_metrics('FactScore', fact_gt_list, fact_score_list)
                # compute_balanced_metrics('ArgScore', arg_gt_list, arg_score_list)
                # compute_balanced_metrics('QScore', q_gt_list, q_score_list)
                # compute_balanced_metrics('ReviewScore', review_gt_list, review_score_list)
    
    def update_eval_w_new_human_annotation(self):
        # load data
        prediction_file = os.path.join(self.save_path, f'eval_{self.subset}_{self.model}_woCH.json')
        new_annotation_file = os.path.join(self.review_path, f'annotation_{self.subset}.json')
        with open(prediction_file) as f:
            eval_review = json.load(f)
        with open(new_annotation_file) as f:
            anno_review = json.load(f)
        
        outputs = []
        for reviews, annos in zip(eval_review, anno_review):

            outputs_reviewer = []
            for reviews_dict, annos_dict in zip(reviews['pairs_by_reviewers'], annos['pairs_by_reviewers']):

                question_pair_list = []
                for q_pair, a_pair in zip(reviews_dict['reviews'], annos_dict['reviews']):
                    eval_dict = q_pair['eval']
                    if eval_dict is None:
                        continue

                    eval_updated_dict = eval_dict.copy()
                    if q_pair['type'] == 'argument':
                        eval_updated_dict['gt_prop_score'] = a_pair['score_coarse_agg']
                        eval_updated_dict['gt_arg_score'] = a_pair['score_agg']
                        eval_updated_dict['list_gt_score'] = [p_pair['score_agg'] for p_pair in a_pair['eval']]
                    else:
                        eval_updated_dict['gt_score'] = a_pair['score_agg']

                    question_pair_list.append({
                        'review': q_pair['review'],
                        'type': q_pair['type'],
                        'eval': eval_updated_dict
                    })
                
                outputs_reviewer.append({
                    'reviewer': reviews_dict['reviewer'],
                    'reviews': question_pair_list,
                })
            
            outputs.append({
                'title': reviews['title'],
                'year': reviews['year'],
                'pairs_by_reviewers': outputs_reviewer
            })

        # save the output file
        with open(os.path.join(self.save_path, f'eval_{self.subset}_{self.model}.json'), 'w') as f:
            json.dump(outputs, f, indent=2, ensure_ascii=False)

    def measure_human_anno_w_external_signal(self):
        anno_file = os.path.join(self.save_path, f'eval_{self.subset}_claude-3-7-sonnet-20250219.json')
        with open(anno_file) as f:
            dataset_anno = json.load(f)
        external_file = os.path.join(f'/home/server23/hyun_workspace/review_gen/outputs_{self.subset}', f'high_impact_weakness_{self.subset}_gpt-5-2025-08-07.json')
        with open(external_file) as f:
            dataset_exter = json.load(f)

        MODE = 'either'     # 'draft_change', 'metareview', 'either'
        def is_ext(review, data_exter, mode=MODE):
            if mode == 'metareview':
                return not review in data_exter['weakness_in_metareview']
            elif mode == 'draft_change':
                return not review in data_exter['weakness_leading_draft_changes']
            else:
                return review in data_exter['weakness_unaddressed']
        
        # reorder external file
        dataset_exter_new = []
        for reviews in dataset_anno:
            for data in dataset_exter:
                if data['title'] == reviews['title']:
                    dataset_exter_new.append(data)
                    break
        assert len(dataset_exter_new) == len(dataset_exter)

        prop_ext_list, prop_gt_list = [], []
        arg_ext_list, arg_gt_list = [], []
        q_ext_list, q_gt_list = [], []
        c_ext_list, c_gt_list = [], []
        review_ext_list, review_gt_list = [], []

        for reviews, data_exter in zip(dataset_anno, dataset_exter_new):
            for reviews_dict in reviews['pairs_by_reviewers']:
                for q_pair in reviews_dict['reviews']:
                    eval_dict = q_pair['eval']
                    if eval_dict is None:
                        continue
                    if q_pair['type'] == 'argument':
                        if eval_dict['gt_arg_score'] is None:
                            continue
                        # prop score
                        if eval_dict['prop_score'] != 3 and eval_dict['gt_prop_score'] != 3:
                            prop_ext_list.append(1 if is_ext(q_pair['review'], data_exter) else 0)
                            prop_gt_list.append(1 if eval_dict['gt_prop_score'] < 3  else 0)
                        # arg score
                        arg_ext_list.append(1 if is_ext(q_pair['review'], data_exter) else 0)
                        arg_gt_list.append(agg_1to5_to_binary(eval_dict['list_gt_score']))
                        # review score
                        review_ext_list.append(1 if is_ext(q_pair['review'], data_exter) else 0)
                        review_gt_list.append(agg_1to5_to_binary(eval_dict['list_gt_score']))
                    else:
                        if eval_dict['gt_score'] is None:
                            continue
                        if eval_dict['gt_score'] == 3 or eval_dict['score'] == 3:
                            continue

                        if q_pair['type'] == 'question':
                            # q score
                            q_ext_list.append(1 if is_ext(q_pair['review'], data_exter) else 0)
                            q_gt_list.append(1 if eval_dict['gt_score'] < 3 else 0)
                        else:
                            # claim score
                            c_ext_list.append(1 if is_ext(q_pair['review'], data_exter) else 0)
                            c_gt_list.append(1 if eval_dict['gt_score'] < 3 else 0)
                        # review score
                        review_ext_list.append(1 if is_ext(q_pair['review'], data_exter) else 0)
                        review_gt_list.append(1 if eval_dict['gt_score'] < 3 else 0)
        print(agreement_metrics(review_ext_list, review_gt_list))
        # print(agreement_metrics(prop_ext_list, prop_gt_list))
        print(agreement_metrics(arg_ext_list, arg_gt_list))
        print(agreement_metrics(q_ext_list, q_gt_list))
        print(agreement_metrics(c_ext_list, c_gt_list))

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--review_path', type=str, default='./data/iclr')
    parser.add_argument('--paper_path', type=str, default='./data/iclr')
    parser.add_argument('--save_path', type=str, default='./outputs/outputs_iclr')
    parser.add_argument('--prompt_path', type=str, default='./prompts/eval')
    parser.add_argument('--subset', type=str, default='iclr')
    parser.add_argument('--model_name', type=str, default='claude-3-7-sonnet-20250219') # gpt-4o-2024-08-06
    parser.add_argument('--max_attempts', type=int, default=5)
    parser.add_argument('--api_key', type=str, default='')
    parser.add_argument('--mode', type=str, choices=['metrics', 'generate', 'generate_qonly'], default='metrics')
    parser.add_argument('--use_author_response', action='store_true')
    args = parser.parse_args()
    if args.use_author_response:
        if args.prompt_path == './prompts/eval':
            args.prompt_path = './prompts/eval_author_response'
        if args.save_path == './outputs/outputs_iclr':
            args.save_path = './outputs/outputs_iclr_author_response'
    return args

if __name__ == '__main__':
    args = parse_args()
    print(args)

    warnings.filterwarnings("ignore")

    if not os.path.isdir(args.save_path):
        os.makedirs(args.save_path)
    
    evaluator = Evaluator(args)
    if args.mode == 'generate':
        evaluator.generate()
    elif args.mode == 'generate_qonly':
        evaluator.generate_Qonly()
    else:
        evaluator.calculate_metrics()
