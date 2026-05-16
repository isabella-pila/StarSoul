"""
StarSoul — Views Django
Página principal com formulário de 3 entradas + endpoint AJAX de classificação.
"""

import json
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

from .ml import classificar_estrela


def index(request):
    """Renderiza a página principal do StarSoul."""
    return render(request, "star/index.html")


@csrf_exempt
def classificar(request):
    """
    Endpoint AJAX POST que recebe os 3 parâmetros estelares e retorna
    a classificação do modelo MLP.
    """
    if request.method != "POST":
        return JsonResponse({"erro": "Método não permitido"}, status=405)

    try:
        dados = json.loads(request.body)
        a_m = float(dados["a_m"])
        luminosidade = float(dados["luminosidade"])
        raio = float(dados["raio"])
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        return JsonResponse({"erro": f"Dados inválidos: {e}"}, status=400)

    resultado = classificar_estrela(a_m, luminosidade, raio)
    return JsonResponse(resultado)
