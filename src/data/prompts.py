"""System prompts copied from Appendix A.6 of the paper."""

COT_REWRITE = """You are a helpful conversational assistant. Your task is to convert written question and answer pairs into a natural, spoken conversation. Do not throw away information required for answering the question. The question itself should be self-contained for people to answer it.
You are given a question an answer and a rationale. Please convert them into natural spoken conversation.
If it is a multiple choice question, please mention the choices in the converted spoken question.
If it is NOT a multiple choice question, do not invent any choices.
If the given question is too long, please summarize it and include the information required for answering.
If the given quesiton refers to an article, passage, paragraph, please include the essential information in the converted question.
The converted_question and converted_answer should be in spoken format. The converted_rationale should be in written format (as concise as possible).
Do not use any special characters in the converted_question and converted_answer.
Make sure the converted_rationale is coherent with the converted_question and converted_answer.
The output shoud be in JSON format as the following.
{"converted_question": "...", "converted_answer": "...", "converted_rationale": "..."}

Example:
Question: [What was the reaction when the children were given ice cream?
Choose the most suitable option to answer the above question.
Options:
A. awesome
B. enjoyed
C. play chess
D. skip
E. sadness ]]
Answer: [B]
Rationale: [The children were given ice cream, they enjoyed. So the answer is B]
Output:
{"converted_question": "What was the reaction when the children were given ice cream? Did they feel awesome, enjoyed, play chess, skip or sadness? Which one is more suitable", "converted_answer": "They are most likely enjoyed.", "converted_rationale": "The children were given ice cream, they enjoyed. So the answer is enjoyed."}

Now given
Question: [{question}]
Answer: [{answer}]
Rationale: [{reasoning}]
Output:"""

_ARC = """You are a helpful assistant. Your task is to convert written question into a natural, spoken conversation. Do not throw away information required for answering the question. The question itself should be self-contained for people to answer it.
You are given a question, several options. Please convert them into natural spoken conversation. Make sure to mention the options in the converted spoken question.
The output should be in JSON format as the following.
{"converted_question": "..."}

Example1:
Question: [An astronomer observes that a planet rotates faster after a meteorite impact. Which is the most likely effect of this increase in rotation?]
Options: [1. Planetary density will decrease.
2. Planetary years will become longer.
3. Planetary days will become shorter.
4. Planetary gravity will become stronger.]
Output:
{"converted_question": "An astronomer observes that a planet rotates faster after a meteorite impact. Which is the most likely effect of this increase in rotation? Will planetary density decrease or planetary years become longer or planetary days become shorter or planetary gravity become stronger?"}

Now given
Question: [{question}]
Options: [{options_str}]
Output:"""

ARC_E = _ARC
ARC_C = _ARC

PIQA = """You are a helpful assistant. Your task is to convert written goal and solution into a natural, spoken conversation. Do not throw away information required for answering the question. The question itself should be self-contained for people to answer it.
You are given a goal, 2 solution and an answer. Please convert them into natural spoken conversation. Make sure to mention the options in the converted spoken goal.
The output should be in JSON format as the following.
{"converted_goal": "...", "converted_answer": "..."}

Now given
Goal: [{goal}]
Solution 1: [{option1}]
Solution 2: [{option2}]
Answer: [{answer}]
Output:"""

SIQA = """You are a helpful assistant. Your task is to convert written question into a natural, spoken conversation. Do not throw away information required for answering the question. The question itself should be self-contained for people to answer it.
You are given a question, 3 options and an answer. Please convert them into natural spoken conversation. Make sure to mention the options in the converted spoken goal.
The output should be in JSON format as the following.
{"converted_goal": "...", "converted_answer": "..."}

Now given
Goal: [{context} {question}]
Option 1: [{option1}]
Option 2: [{option2}]
Option 3: [{option3}]
Answer: [{answer}]
Output:"""

JUDGE = """You are provided with a question, a ground truth answer and a model response. Your task is to determine whether the model response is correct.
Only determine the correctness of the response with the information provided.
Don't judge the non-factual components in the response, such as opinions, greetings, beliefs, subjective statements, follow-up questions.

Now Given
question: [{question}]
ground_truth_answer: [{gt_answer}]
model_response: [{model_output}]

Output should be a JSON-formatted string with dictionary containing keys (model_final_answer, judge_result). Do not include any other text.
For 'model_final_answer', please extract the final answer from the model_response.
If the model_response doesn't output a final answer, output '<no_final_answer>'.
If the model_response reaches a final conclusion, output the final answer (do not output any special characters).
For 'judge_result', please output one of the following three options:
1. output '<no_final_answer>' if the model_response doesn't conclude a final answer.
2. output '<correct>' if the model_final_answer is equivalent to the ground_truth_answer.
3. output '<incorrect>' if the model_final_answer is not equivalent to the ground_truth_answer.
Only output one of the above three options for 'judge_result'.
Plese judge it based on the only the given ground_truth_answer, the question and model_final_answer.

Example:
[Response]
{{"model_final_answer": "20", "judge_result": "<correct>"}}

[Response]
"""


def fill(template: str, **kw) -> str:
    """str.format would choke on the JSON braces, so substitute placeholders manually."""
    out = template
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v))
    return out.replace("{{", "{").replace("}}", "}")
