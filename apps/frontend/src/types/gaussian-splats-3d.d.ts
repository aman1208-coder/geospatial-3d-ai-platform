// Minimal typings for @mkkellogg/gaussian-splats-3d@0.4.7 (the package ships no .d.ts).
declare module "@mkkellogg/gaussian-splats-3d" {
  export const SceneFormat: { Ply: number; Splat: number; KSplat: number };

  export interface ViewerOptions {
    rootElement?: HTMLElement;
    cameraUp?: number[];
    initialCameraPosition?: number[];
    initialCameraLookAt?: number[];
    selfDrivenMode?: boolean;
    useBuiltInControls?: boolean;
    sharedMemoryForWorkers?: boolean;
    gpuAcceleratedSort?: boolean;
    dynamicScene?: boolean;
    antialiased?: boolean;
  }

  export interface AddSplatSceneOptions {
    format?: number;
    showLoadingUI?: boolean;
    progressiveLoad?: boolean;
    splatAlphaRemovalThreshold?: number;
    onProgress?: (percent: number, label: string, stage: number) => void;
  }

  export class Viewer {
    constructor(options?: ViewerOptions);
    camera: { fov?: number; position: { set(x: number, y: number, z: number): void } };
    splatMesh?: {
      getSplatCount(includeSinceLastBuild?: boolean): number;
      getSplatCenter(
        index: number,
        out: { x: number; y: number; z: number },
        applySceneTransform?: boolean
      ): void;
    } | null;
    controls: { target: { set(x: number, y: number, z: number): void }; update(): void };
    addSplatScene(url: string, options?: AddSplatSceneOptions): Promise<void>;
    start(): void;
    dispose(): Promise<void> | void;
  }
}
