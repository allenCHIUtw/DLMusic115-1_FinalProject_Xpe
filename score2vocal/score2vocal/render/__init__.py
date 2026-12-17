"""階段 4：發聲。每個 renderer 都是 render(job, wav_path)，在 RENDERERS 登記後就能從命令列選用。"""
from . import ddsp, musescore, svs, timidity

RENDERERS = {"timidity": timidity.render, "musescore": musescore.render,
             "svs": svs.render, "ddsp": ddsp.render}
