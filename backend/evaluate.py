
import time

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langsmith import Client

from llm import ingest_pdf, ask_document, llm


# --------------------------------------------------
# 1. PDF Ingestion
# --------------------------------------------------

PDF_PATH = r"C:\Users\zaiha\Downloads\sample_test_document_renewable_energy.pdf"

ingestion_result = ingest_pdf(PDF_PATH)


# --------------------------------------------------
# 2. Rate Limit Helper
# --------------------------------------------------

def is_rate_limit_error(error):
    error_message = str(error).lower()

    return (
        "429" in error_message
        or "resource_exhausted" in error_message
        or "rate limit" in error_message
    )


# --------------------------------------------------
# 3. Target Function
# --------------------------------------------------

def target(inputs: dict):

    question = inputs["input"]

    for attempt in range(2):

        try:
            result = ask_document(question, ingestion_result)

            answer = result.get("answer")

            if not answer:
                raise ValueError("DocuMind returned an empty answer")

            return {
                "answer": answer
            }

        except Exception as error:

            if is_rate_limit_error(error) and attempt == 0:
                print("\nRate limit reached. Waiting 60 seconds...")
                time.sleep(60)
                continue

            print(f"\nTarget failed: {error}")

            return {
                "answer": "",
                "error": str(error)
            }


# --------------------------------------------------
# 4. Evaluation Model
# --------------------------------------------------

class CorrectnessGrade(BaseModel):

    score: bool = Field(
        description="Whether the generated answer is correct compared to the reference answer"
    )

    reason: str = Field(
        description="Brief explanation for the evaluation score"
    )


# --------------------------------------------------
# 5. Correctness Evaluator
# --------------------------------------------------

prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """You are an evaluator for a PDF-based question answering system.

Compare the generated answer with the reference answer.

Rules:
1. Check whether the generated answer conveys the same important facts.
2. Different wording is acceptable.
3. Extra details are acceptable only if they are factually correct.
4. Mark incorrect if important facts are missing or contradicted.
5. Do not reward unsupported claims.

Return a correctness score and a brief reason."""
    ),

    (
        "human",
        """Question:
{question}

Reference answer:
{reference_answer}

Generated answer:
{generated_answer}"""
    )

])

judge = llm.with_structured_output(CorrectnessGrade)


def correctness_evaluator(
    inputs: dict,
    outputs: dict,
    reference_outputs: dict
):

    try:

        # Get reference answer
        reference_answer = (
            reference_outputs.get("reference output")
            or next(iter(reference_outputs.values()), None)
        )

        if not reference_answer:
            return {
                "key": "correctness",
                "score": False,
                "comment": "Reference answer is missing."
            }

        # Handle failed target execution
        generated_answer = outputs.get("answer", "")

        if not generated_answer:

            return {
                "key": "correctness",
                "score": False,
                "comment": outputs.get(
                    "error",
                    "DocuMind did not generate an answer."
                )
            }

        # Prepare evaluation prompt
        evaluation_input = prompt.invoke({

            "question": inputs["input"],
            "reference_answer": reference_answer,
            "generated_answer": generated_answer

        })

        # Call evaluator model
        for attempt in range(2):

            try:

                result = judge.invoke(evaluation_input)

                return {
                    "key": "correctness",
                    "score": result.score,
                    "comment": result.reason
                }

            except Exception as error:

                if is_rate_limit_error(error) and attempt == 0:

                    print("\nEvaluator rate limit reached. Waiting 60 seconds...")
                    time.sleep(60)
                    continue

                raise error

    except Exception as error:

        print(f"\nEvaluator failed: {error}")

        return {
            "key": "correctness",
            "score": False,
            "comment": f"Evaluation failed: {error}"
        }

    finally:

        # Keep requests spaced between examples
        time.sleep(30)


# --------------------------------------------------
# 6. LangSmith Evaluation
# --------------------------------------------------

if __name__ == "__main__":

    client = Client()

    results = client.evaluate(

        target,

        data="documind_evaluation_dataset",

        evaluators=[correctness_evaluator],

        experiment_prefix="DocuMind-Baseline",

        description="Initial evaluation of DocuMind AI using 8 test questions.",

        max_concurrency=1

    )

    print("\nEvaluation completed!")
    print(results)
