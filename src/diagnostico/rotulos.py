"""Nomes em português das 30 características da base."""

GRUPOS = {"mean": "Média", "se": "Erro padrão", "worst": "Pior valor"}
MEDIDAS = {
    "radius": "Raio",
    "texture": "Textura",
    "perimeter": "Perímetro",
    "area": "Área",
    "smoothness": "Suavidade",
    "compactness": "Compacidade",
    "concavity": "Concavidade",
    "concave points": "Pontos côncavos",
    "symmetry": "Simetria",
    "fractal_dimension": "Dimensão fractal",
}


def separar(caracteristica):
    """`concave points_worst` -> ("concave points", "worst")."""
    medida, _, grupo = caracteristica.rpartition("_")
    return medida, grupo


def rotulo(caracteristica):
    medida, grupo = separar(caracteristica)
    return f"{MEDIDAS[medida]} ({GRUPOS[grupo].lower()})"


def numero(valor, casas=4):
    """Formata no padrão brasileiro: 1234.5 -> 1.234,50."""
    return f"{valor:,.{casas}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def porcentagem(valor, casas=1):
    return f"{numero(100 * valor, casas)}%"
