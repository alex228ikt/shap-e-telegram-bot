import numpy as np
import torch
import os
import time
import matplotlib.pyplot as plt
from shap_e.diffusion.sample import sample_latents
from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
from shap_e.models.download import load_model, load_config
from shap_e.util.notebooks import decode_latent_mesh

# Загрузка моделей
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
xm = load_model('transmitter', device=device)
model = load_model('text300M', device=device)
diffusion = diffusion_from_config(load_config('diffusion'))

def generate_3d(prompt, steps=32): 
    print(f"🚀 Запуск генерации: {prompt} | Итераций: {steps}")
    
    latents = sample_latents(
        batch_size=1, model=model, diffusion=diffusion,
        guidance_scale=15.0, model_kwargs=dict(texts=[prompt]),
        progress=True, clip_denoised=True, use_fp16=False,
        use_karras=True, karras_steps=steps,
        sigma_min=1e-3, sigma_max=160, s_churn=0,
    )
    
    latent = latents[0]
    os.makedirs("my_models", exist_ok=True)
    base_name = f"model_{int(time.time())}"
    obj_path = f"my_models/{base_name}.obj"
    png_path = f"my_models/{base_name}.png"
    
    mesh_out = decode_latent_mesh(xm, latent)
    verts = mesh_out.verts.cpu().numpy()
    faces = mesh_out.faces.cpu().numpy()

    # Сохраняем OBJ
    with open(obj_path, "w") as f:
        for v_coords in verts:
            f.write(f"v {v_coords[0]} {v_coords[1]} {v_coords[2]}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
            
    # Превью (Matplotlib)
    try:
        # Устанавливаем черный фон сразу при создании фигуры
        fig = plt.figure(figsize=(6, 6), facecolor='black')
        ax = fig.add_subplot(111, projection='3d')
        ax.set_facecolor('black') 
        
        v_points = verts[::2] 
        ax.scatter(v_points[:, 0], v_points[:, 1], v_points[:, 2], 
                   c=v_points[:, 2], s=3, cmap='inferno', edgecolor='none', alpha=0.8)
        
        # Фикс масштаба
        max_range = np.array([verts[:,0].max()-verts[:,0].min(), 
                             verts[:,1].max()-verts[:,1].min(), 
                             verts[:,2].max()-verts[:,2].min()]).max() / 2.0
        mid = verts.mean(axis=0)
        
        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

        ax.view_init(elev=25, azim=135)
        ax.set_axis_off() # Скрываем сетку

        plt.savefig(png_path, bbox_inches='tight', pad_inches=0, facecolor='black')
        plt.close(fig)
        print(f"✅ Файлы сохранены: {obj_path}")
    except Exception as e:
        print(f"⚠️ Ошибка отрисовки: {e}")
        png_path = None

    return obj_path, png_path