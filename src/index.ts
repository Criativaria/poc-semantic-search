import { pipeline, cos_sim } from "@huggingface/transformers";

async function main() {
  const extractor = await pipeline(
    "feature-extraction",
    "intfloat/multilingual-e5-base"
  );

  const searchWord = "ordem paranormal";

  const phrasesToCompare = [
    "kian sabe",
    "Playful kittens jump between cushions",
    "O carro azul está estacionado na garagem",
    "Cute cats purr contentedly in the sun",
    "A receita do bolo de chocolate é deliciosa",
    "Little furry friends are loyal companions",
    "Programação em TypeScript é muito eficiente",
    "Adorable pets meow for attention and affection",
    "A montanha nevada oferece uma vista espetacular",
    "The guitar music filled the concert hall",
    "Cozinhar é uma arte que exige paciência",
    "Children play happily in the park",
    "O telescópio revelou galáxias distantes",
    "Coffee tastes better on a rainy morning",
  ];

  async function getVectorEmbedding(phrase: string) {
    const response = await extractor(phrase, {
      pooling: "mean",
      normalize: true,
    });

    return Array.from(response.data);
  }
  const searchWordEmbedding: number[] = await getVectorEmbedding(searchWord);
  let bestScore: number = Number.NEGATIVE_INFINITY;
  let bestPhrase: string = "";

  for (const phrase of phrasesToCompare) {
    const phraseEmbedding: number[] = await getVectorEmbedding(phrase);

    const score = cos_sim(phraseEmbedding, searchWordEmbedding);

    if (score >= bestScore) {
      bestScore = score;
      bestPhrase = phrase;
    }
  }
  console.log(bestScore, bestPhrase);
}

main();
