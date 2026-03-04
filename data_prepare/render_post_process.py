
import os             
import cv2        
import numpy as np
from PIL import Image
import argparse
import open3d as o3d
import trimesh
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

def sample_points(source_path, target_path, num_points=200000):
    #读取.obj文件，在面上sample点和normal
    mesh = trimesh.load(source_path, force ='mesh')
    point, idx = trimesh.sample.sample_surface(mesh, num_points) #N * 3
    normals = mesh.face_normals[idx]  #N * 3
    
    #点和法向需要绕x轴旋转90度
    #旋转矩阵
    '''rotation_matrix = np.array([[1, 0, 0],
                                [0, 0, -1],
                                [0, 1, 0]])
    point = point @ rotation_matrix.T
    normals = normals @ rotation_matrix.T'''

    #保存点和法向
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(point)
    pcd.normals = o3d.utility.Vector3dVector(normals)
    o3d.io.write_point_cloud(target_path, pcd)
    


def post_process(args):
    
    object_name = args.object_path.split(os.sep)[-1].split('.')[0]
    '''
    pointcloud_path = os.path.join(args.output_dir, object_name, 'pointcloud.npz')
    pointcloud = np.load(pointcloud_path)
    vertices = pointcloud['vertices']
    normals = pointcloud['normals']
    
    pointcloud_output_path = os.path.join(args.output_dir, object_name, 'pointcloud_output.ply')
    pointcloud_data = o3d.geometry.PointCloud()
    pointcloud_data.points = o3d.utility.Vector3dVector(vertices)
    pointcloud_data.normals = o3d.utility.Vector3dVector(normals)
    o3d.io.write_point_cloud(pointcloud_output_path, pointcloud_data)
    #os.remove(pointcloud_path)
    '''
    obj_path = os.path.join(args.output_dir, object_name, 'geometry', 'pointcloud.obj')
    pointcloud_path = os.path.join(args.output_dir, object_name, 'geometry', 'pointcloud.ply')
    #sample_points(obj_path, pointcloud_path)

    
    albedo_dir = os.path.join(args.output_dir, object_name, 'albedo')
    mr_dir = os.path.join(args.output_dir, object_name, 'roughness_metallic')
    normal_dir = os.path.join(args.output_dir, object_name, 'normal')
    depth_dir = os.path.join(args.output_dir, object_name, 'depth')
    render_dir = os.path.join(args.output_dir, object_name, 'rendering')
    mask_dir = os.path.join(args.output_dir, object_name, 'mask')
    position_dir = os.path.join(args.output_dir, object_name, 'position')
    bump_dir = os.path.join(args.output_dir, object_name, 'bump')
    os.makedirs(mask_dir, exist_ok=True)
    
    albedo_files = os.listdir(albedo_dir)
    albedo_files.sort()
    for raw_file in albedo_files:
        base_name = raw_file.split('.')[0]
        old_albedo_path = os.path.join(albedo_dir, base_name + '.png')
        old_mr_path = os.path.join(mr_dir, base_name + '.png')
        old_normal_path = os.path.join(normal_dir, base_name + '.png')
        '''old_depth_path = os.path.join(depth_dir, base_name + '.exr')
        old_bump_path = os.path.join(bump_dir, base_name + '.png')
        old_position_path = os.path.join(position_dir, base_name + '.png')'''

        albedo_path = os.path.join(albedo_dir, base_name + '.jpg')
        mr_path = os.path.join(mr_dir, base_name + '.jpg')
        normal_path = os.path.join(normal_dir, base_name + '.jpg')
        mask_path = os.path.join(mask_dir, base_name + '.png')
        '''depth_path = os.path.join(depth_dir, base_name + '.png')
        position_path = os.path.join(position_dir, base_name + '.jpg')
        bump_path = os.path.join(bump_dir, base_name + '.jpg')'''
        
        
        # convert all to jpg 
        
        albedo = np.array(Image.open(old_albedo_path))
        mr = np.array(Image.open(old_mr_path))
        normal = np.array(Image.open(old_normal_path))
        H, W = albedo.shape[0:2]
        mask = albedo[:, :, 3] > 0

        '''depth = cv2.imread(old_depth_path, cv2.IMREAD_UNCHANGED)
        depth = depth[:, :, 0] * mask
        mask = mask & (depth > 1e-6)
        depth = depth * mask'''
    
        albedo = albedo[:, :, 0:3] * mask.reshape(H, W, 1)
        mr = mr[:, :, 0:3] * mask.reshape(H, W, 1)
        normal = normal[:, :, 0:3] * mask.reshape(H, W, 1)

        albedo = Image.fromarray(albedo.astype(np.uint8))
        mr = Image.fromarray(mr.astype(np.uint8))
        normal = Image.fromarray(normal.astype(np.uint8))
        #depth范围大概是0到10，直接*1000保存
        #depth = Image.fromarray((depth * 1000).astype(np.uint16))
        mask = Image.fromarray((mask * 255).astype(np.uint8))
        
        #save and remove
        mask.save(mask_path)
        mr.save(mr_path)
        normal.save(normal_path)
        albedo.save(albedo_path)
        #depth.save(depth_path)
        os.remove(old_albedo_path)
        os.remove(old_mr_path)
        #os.remove(old_depth_path)
        os.remove(old_normal_path)
        
        '''mask = np.array(Image.open(mask_path)) > 0
        bump = np.array(Image.open(old_bump_path))
        bump = bump[:, :, 0:3] * mask[:, :, np.newaxis]
        position = np.array(Image.open(old_position_path))
        position = position[:, :, 0:3] * mask[:, :, np.newaxis]
        bump = Image.fromarray(bump.astype(np.uint8))
        position = Image.fromarray(position.astype(np.uint8))
        bump.save(bump_path)
        position.save(position_path)
        os.remove(old_bump_path)
        os.remove(old_position_path)'''
    
    
    for old_render_path in os.listdir(render_dir):
        if not old_render_path.endswith('.png'):
            os.remove(os.path.join(render_dir, old_render_path))
            continue
        base_name = old_render_path.split('.')[0].split('_')[0] + '_0001'
        mask_path = os.path.join(mask_dir, base_name + '.png')
        mask = np.array(Image.open(mask_path))
        mask = (mask > 0).reshape(mask.shape[0], mask.shape[1], 1)
        render = np.array(Image.open(os.path.join(render_dir, old_render_path)))
        render = render[:, :, 0:3] * mask
        render = Image.fromarray(render.astype(np.uint8))
        
        render_path = os.path.join(render_dir, old_render_path.split('.')[0] + '.jpg')
        render.save(render_path)
        os.remove(os.path.join(render_dir, old_render_path))
    
        
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--object_path", type=str, default='/home/shenguanlin/ObjaverseData/glbs/000-005/02c3264190234d00b7cfd095d06a03c3.glb')
    parser.add_argument("--output_dir", type=str, default="/home/shenguanlin/ObjaverseRender/render")
    args = parser.parse_args()
    post_process(args)