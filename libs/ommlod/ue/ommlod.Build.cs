// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

using System.IO;
using UnrealBuildTool;

// ommlod 1.2.0 as an Unreal Engine ThirdParty module (Engine/Source/ThirdParty/ommlod,
// with this file and ommlod.tps next to include/ and src/). The consumer compiles the
// library's .cpp files into its own module through wrapper translation units that
// include them by name, so this External module only exposes the include and src roots.
public class ommlod : ModuleRules
{
	public ommlod(ReadOnlyTargetRules Target) : base(Target)
	{
		Type = ModuleType.External;

		// Public API headers (ommlod.h, ommlod_gpu_types.h, ommlod_cpu_bake.h, ...).
		PublicSystemIncludePaths.Add(Path.Combine(ModuleDirectory, "include"));

		// The wrapper translation units include the private headers and the .cpp files by bare name.
		PublicSystemIncludePaths.Add(Path.Combine(ModuleDirectory, "src"));
	}
}
