import typer
from rich import print
from ..core.types import PipelineInput
from ..agents.retriever import RetrieverAgent
from ..agents.model_generator import ModelGeneratorAgent
from ..agents.rubric_generator import RubricGeneratorAgent
from ..agents.evaluator import EvaluatorAgent
from ..agents.reflector import ReflectorAgent
from ..agents.aggregator import Aggregator
from .graph import build_graph

app = typer.Typer(help="Auto-Eval CLI")

@app.command()
def run(
    question: str = typer.Option(..., help="The question text"),
    student_answer: str = typer.Option(..., "--answer", "--student-answer", help="The student's answer"),
    top_k: int = typer.Option(5, help="Number of top passages to retrieve"),
    use_graph: bool = typer.Option(False, help="Use graph-based multi-agent pipeline")
):
    inp = PipelineInput(question=question, student_answer=student_answer, top_k=top_k)

    retriever = RetrieverAgent()
    model_gen = ModelGeneratorAgent()
    rubric_gen = RubricGeneratorAgent()
    evaluator = EvaluatorAgent()
    reflector = ReflectorAgent()
    aggregator = Aggregator()

    if use_graph:
        graph = build_graph()
        state = {
            "question": inp.question,
            "student_answer": inp.student_answer,
            "top_k": inp.top_k,
            "retriever": retriever,
            "model_gen": model_gen,
            "rubric_gen": rubric_gen,
            "evaluator": evaluator,
            "reflector": reflector,
            "aggregator": aggregator,
        }
        out = graph.invoke(state)
        print(out["result"].model_dump())
        return

    retrieved = retriever.retrieve(inp.question, inp.top_k)
    passages_text = "\n".join(p.text for p in retrieved.passages)

    model_answer = model_gen.generate(inp.question, inp.student_answer, passages_text)
    rubric = rubric_gen.finalize(model_answer.candidate_rubric)
    evaluation = evaluator.evaluate(inp.question, inp.student_answer, model_answer.answer, rubric.rubric_text, passages_text)
    reflection = reflector.reflect(passages_text, evaluation.feedback)

    confidence = evaluation.confidence or 0.0
    if reflection.confidence_adjustment:
        confidence = max(0.0, min(1.0, confidence + reflection.confidence_adjustment))

    result = aggregator.aggregate(evaluation.score, evaluation.feedback, model_answer.answer, rubric.rubric_text, [p.id for p in retrieved.passages], confidence)

    print(result.model_dump())

if __name__ == "__main__":
    app()
