# Avistar · Que pássaro é esse?

Site que identifica aves brasileiras por foto. O modelo (ResNet50V2, 1953 espécies) roda **no navegador** com TensorFlow.js, então a foto do usuário não sai do dispositivo e o site não precisa de servidor com Python ou GPU.

## Estrutura

```
index.html            página
css/style.css         visual
js/app.js             carregamento do modelo, classificação, câmera, catálogo
modelo_site/
  modelo/             model.json + 7 shards .bin (TF.js graph model)
  bioclip/            bioclip_birds.int8.onnx (BioCLIP fine-tuned, opcional no dropdown)
  especies.json       nomes das 1953 classes, na ordem da saída dos DOIS modelos
  info.json           metadados (arquitetura, acurácia…)
```

## Rodar localmente

O navegador não carrega o modelo abrindo o `index.html` com duplo clique (`file://`). É preciso um servidor:

```powershell
python -m http.server 8000
```

Depois abra http://localhost:8000.

## Publicar (grátis)

É um site estático, então qualquer hospedagem estática serve:

- **GitHub Pages:** suba a pasta para um repositório e ative *Settings → Pages → Deploy from branch*.
- **Netlify / Vercel:** arraste a pasta no painel ou conecte o repositório.

Não publique o `results.zip` (é uma cópia do modelo, 27 MB).
A câmera ao vivo exige HTTPS; essas hospedagens já fornecem.

## Detalhes técnicos

- Entrada: a foto inteira é redimensionada para 224×224, sem recorte, com pixels 0–255 (igual ao treino).
- O modelo fica salvo no IndexedDB do navegador depois da 1ª visita. Ao trocar o modelo, mude `CACHE_KEY` em `js/app.js`.
- A foto de referência e o resumo vêm da API da Wikipédia em português (só o nome da espécie é consultado, nunca a foto).
- Os links de cada espécie apontam para o WikiAves.

## Segundo modelo: BioCLIP

O dropdown "Modelo" alterna entre a ResNet50V2 (TF.js) e o OpenCLIP ViT-B-16 (ONNX, via onnxruntime-web). O OpenCLIP só é baixado quando escolhido.
