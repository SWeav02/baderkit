import { useEffect, useRef } from "react";
import * as THREE from "three";
import { TrackballControls } from "three/examples/jsm/controls/TrackballControls.js";
import type { MeshPayload } from "../api/client";

interface Props {
  geometryData: any | null;
  surfaceMesh: MeshPayload | null;
  surfaceColor: string;
  surfaceOpacity: number;
  showLattice: boolean;
  cameraPreset: { h: number; k: number; l: number; nonce: number } | null;
}

export function Viewport3D({
  geometryData,
  surfaceMesh,
  surfaceColor,
  surfaceOpacity,
  showLattice,
  cameraPreset,
}: Props) {
  const hostRef = useRef<HTMLDivElement>(null);
  const groupRef = useRef<THREE.Group | null>(null);
  const surfaceRef = useRef<THREE.Mesh | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<TrackballControls | null>(null);
  const centerRef = useRef(new THREE.Vector3());

  // Initialize a single shared WebGL2 context across all tabs
  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#0c0e14");
    const camera = new THREE.PerspectiveCamera(42, 1, 0.05, 500);
    camera.position.set(14, 10, 14);
    const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.toneMapping = THREE.NoToneMapping;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    el.appendChild(renderer.domElement);

    const controls = new TrackballControls(camera, renderer.domElement);
    controls.rotateSpeed = 3.0;
    controls.zoomSpeed = 1.2;
    controls.panSpeed = 0.85;
    controls.staticMoving = false;
    controls.dynamicDampingFactor = 0.16;

    // VESTA-style ambient + soft camera-attached headlight lighting
    scene.add(new THREE.AmbientLight(0xffffff, 0.78));
    scene.add(new THREE.HemisphereLight(0xffffff, 0xe2e8f0, 0.32));
    const headlight = new THREE.DirectionalLight(0xffffff, 0.45);
    headlight.position.set(0.35, 0.5, 1.0);
    camera.add(headlight);
    scene.add(camera);

    const group = new THREE.Group();
    scene.add(group);
    groupRef.current = group;
    cameraRef.current = camera;
    controlsRef.current = controls;

    const resize = () => {
      const r = el.getBoundingClientRect();
      camera.aspect = Math.max(0.1, r.width / Math.max(1, r.height));
      camera.updateProjectionMatrix();
      renderer.setSize(r.width, r.height);
      controls.handleResize();
    };
    const ro = new ResizeObserver(resize);
    ro.observe(el);

    let raf = 0;
    const tick = () => {
      raf = requestAnimationFrame(tick);
      controls.update();
      renderer.render(scene, camera);
    };
    tick();

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === el) el.removeChild(renderer.domElement);
    };
  }, []);

  // Update atoms, bonds, polyhedra, and lattice wireframe
  useEffect(() => {
    const group = groupRef.current;
    if (!group) return;
    while (group.children.length) {
      const child = group.children.pop()!;
      if ((child as THREE.Mesh).geometry) (child as THREE.Mesh).geometry.dispose();
    }
    surfaceRef.current = null;
    if (!geometryData) return;

    const sphereGeo = new THREE.SphereGeometry(1, 24, 18);
    const color = new THREE.Color();
    const matrix = new THREE.Matrix4();
    const atoms = geometryData.atoms || [];
    if (atoms.length > 0) {
      const inst = new THREE.InstancedMesh(
        sphereGeo,
        new THREE.MeshStandardMaterial({ roughness: 0.25, metalness: 0.15 }),
        atoms.length
      );
      atoms.forEach((a: any, idx: number) => {
        matrix.makeTranslation(a.position[0], a.position[1], a.position[2]);
        matrix.scale(new THREE.Vector3(a.radius, a.radius, a.radius));
        inst.setMatrixAt(idx, matrix);
        inst.setColorAt(idx, color.set(a.color));
      });
      inst.instanceMatrix.needsUpdate = true;
      if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
      group.add(inst);
    }

    if (showLattice && geometryData.lattice_edges) {
      const pts: THREE.Vector3[] = [];
      for (const [p0, p1] of geometryData.lattice_edges) {
        pts.push(
          new THREE.Vector3(p0[0], p0[1], p0[2]),
          new THREE.Vector3(p1[0], p1[1], p1[2])
        );
      }
      group.add(
        new THREE.LineSegments(
          new THREE.BufferGeometry().setFromPoints(pts),
          new THREE.LineBasicMaterial({ color: 0x6b7280 })
        )
      );
    }

    if (geometryData.center && controlsRef.current) {
      const [cx, cy, cz] = geometryData.center;
      centerRef.current.set(cx, cy, cz);
      controlsRef.current.target.copy(centerRef.current);
    }
  }, [geometryData, showLattice]);

  // Update streamed binary isosurface mesh
  useEffect(() => {
    const group = groupRef.current;
    if (!group) return;
    if (surfaceRef.current) {
      group.remove(surfaceRef.current);
      surfaceRef.current.geometry.dispose();
      (surfaceRef.current.material as THREE.Material).dispose();
      surfaceRef.current = null;
    }
    if (!surfaceMesh || surfaceMesh.indices.length === 0) return;

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(surfaceMesh.positions, 3));
    geo.setAttribute("normal", new THREE.BufferAttribute(surfaceMesh.normals, 3));
    geo.setIndex(new THREE.BufferAttribute(surfaceMesh.indices, 1));
    const mat = new THREE.MeshStandardMaterial({
      color: surfaceColor,
      opacity: surfaceOpacity,
      transparent: surfaceOpacity < 1,
      side: THREE.DoubleSide,
      roughness: 0.76,
      metalness: 0.0,
      flatShading: false,
    });
    const mesh = new THREE.Mesh(geo, mat);
    surfaceRef.current = mesh;
    group.add(mesh);
  }, [surfaceMesh, surfaceColor, surfaceOpacity]);

  useEffect(() => {
    if (!cameraPreset || !cameraRef.current) return;
    const { h, k, l } = cameraPreset;
    const t = centerRef.current;
    cameraRef.current.position.set(
      t.x + h * 18 + (h ? 0 : 0.1),
      t.y + k * 18 + (k ? 0 : 0.1),
      t.z + l * 18
    );
  }, [cameraPreset]);

  return <div ref={hostRef} className="w-full h-full" />;
}
